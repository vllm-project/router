//! Watch Service discovery inputs and resolve complete per-Service endpoint sets.

use std::{collections::BTreeMap, fmt::Debug, time::Duration};

use futures::{stream, Stream, StreamExt};
use k8s_openapi::api::{core::v1::Service, discovery::v1::EndpointSlice};
use kube::{
    runtime::watcher::{self, Event},
    Api, Client, Resource,
};
use serde::de::DeserializeOwned;
use tokio::time::{self, Instant};

use crate::service_discovery::service_endpoints::{
    parse_service, resolve_endpoints, AddressFamily, EndpointResolution, SERVICE_NAME_LABEL,
};

/// Complete desired discovery state, keyed by Service name in the watched namespace.
pub type ServiceEndpointSnapshot = BTreeMap<String, EndpointResolution>;

#[derive(Debug, thiserror::Error)]
#[error("{resource} watch failed: {source}")]
pub struct ServiceEndpointWatchError {
    pub resource: &'static str,
    #[source]
    pub source: Box<watcher::Error>,
}

/// Watch selected Services and all EndpointSlices in one namespace.
///
/// Both lists must complete before the first output. On a watch error the
/// affected resource starts a fresh list with backoff. While either list is
/// in progress, consumers keep their last snapshot. Errors are yielded as
/// stream items, so consumers must continue polling to recover.
///
/// The inputs are independently synchronized Kubernetes collections. The
/// resolver validates Slice ownership when the streams observe changes in
/// different orders. Dropping the stream stops both watches.
pub fn watch_service_endpoints(
    client: Client,
    namespace: &str,
    service_selector: &str,
    family: AddressFamily,
) -> impl Stream<Item = Result<ServiceEndpointSnapshot, ServiceEndpointWatchError>> {
    let services = restartable_watch(
        Api::<Service>::namespaced(client.clone(), namespace),
        watcher::Config::default().labels(service_selector),
    )
    .map(|event| Observation::Service(Box::new(event)));
    let slices = restartable_watch(
        Api::<EndpointSlice>::namespaced(client, namespace),
        watcher::Config::default(),
    )
    .map(|event| Observation::Slice(Box::new(event)));
    let mut state = DiscoveryState::default();

    stream::select(services, slices)
        .filter_map(move |observation| futures::future::ready(state.observe(observation, family)))
}

fn restartable_watch<K>(
    api: Api<K>,
    config: watcher::Config,
) -> impl Stream<Item = watcher::Result<Event<K>>>
where
    K: Resource + Clone + DeserializeOwned + Debug + Send + 'static,
{
    // Restart from LIST after any error, including a 410 at WATCH startup.
    // Retrying with a fresh watcher also discards any interrupted list pages.
    const INITIAL_RETRY: Duration = Duration::from_secs(1);
    const MAX_RETRY: Duration = Duration::from_secs(300);
    stream::unfold(
        (api, config, None, INITIAL_RETRY, None),
        |(api, config, current, delay, retry_at)| async move {
            if let Some(deadline) = retry_at {
                time::sleep_until(deadline).await;
            }
            let mut current =
                current.unwrap_or_else(|| Box::pin(watcher::watcher(api.clone(), config.clone())));
            let item = current.next().await?;
            // Init and InitApply can precede another failed list page.
            // Reset the retry delay only after a complete list.
            let (current, delay, retry_at) = match &item {
                Err(_) => (
                    None,
                    (delay * 2).min(MAX_RETRY),
                    Some(Instant::now() + delay),
                ),
                Ok(Event::InitDone) => (Some(current), INITIAL_RETRY, None),
                _ => (Some(current), delay, None),
            };
            Some((item, (api, config, current, delay, retry_at)))
        },
    )
}

enum Observation {
    Service(Box<watcher::Result<Event<Service>>>),
    Slice(Box<watcher::Result<Event<EndpointSlice>>>),
}

struct ObjectCache<K> {
    committed: Option<BTreeMap<String, K>>,
    staging: Option<BTreeMap<String, K>>,
}

impl<K> Default for ObjectCache<K> {
    fn default() -> Self {
        Self {
            committed: None,
            staging: None,
        }
    }
}

impl<K: Resource> ObjectCache<K> {
    fn observe(
        &mut self,
        event: watcher::Result<Event<K>>,
        resource: &'static str,
    ) -> Result<bool, ServiceEndpointWatchError> {
        match event {
            Ok(Event::Init) => self.staging = Some(BTreeMap::new()),
            Ok(Event::InitApply(object)) => {
                if let (Some(staging), Some(name)) = (&mut self.staging, &object.meta().name) {
                    staging.insert(name.clone(), object);
                }
            }
            Ok(Event::InitDone) => {
                if let Some(snapshot) = self.staging.take() {
                    self.committed = Some(snapshot);
                    return Ok(true);
                }
            }
            Ok(Event::Apply(object)) => {
                if let (Some(committed), Some(name)) = (self.current_mut(), &object.meta().name) {
                    committed.insert(name.clone(), object);
                    return Ok(true);
                }
            }
            Ok(Event::Delete(object)) => {
                if let (Some(committed), Some(name), Some(uid)) =
                    (self.current_mut(), &object.meta().name, &object.meta().uid)
                {
                    // A delete for an old UID must not remove a same-name successor.
                    if committed
                        .get(name)
                        .is_some_and(|current| current.meta().uid.as_ref() == Some(uid))
                    {
                        committed.remove(name);
                        return Ok(true);
                    }
                }
            }
            Err(source) => {
                self.staging = Some(BTreeMap::new());
                return Err(ServiceEndpointWatchError {
                    resource,
                    source: Box::new(source),
                });
            }
        }
        Ok(false)
    }

    fn current(&self) -> Option<&BTreeMap<String, K>> {
        if self.staging.is_some() {
            return None;
        }
        self.committed.as_ref()
    }

    fn current_mut(&mut self) -> Option<&mut BTreeMap<String, K>> {
        if self.staging.is_some() {
            return None;
        }
        self.committed.as_mut()
    }
}

#[derive(Default)]
struct DiscoveryState {
    services: ObjectCache<Service>,
    slices: ObjectCache<EndpointSlice>,
}

impl DiscoveryState {
    fn observe(
        &mut self,
        observation: Observation,
        family: AddressFamily,
    ) -> Option<Result<ServiceEndpointSnapshot, ServiceEndpointWatchError>> {
        let changed = match observation {
            Observation::Service(event) => self.services.observe(*event, "Service"),
            Observation::Slice(event) => self.slices.observe(*event, "EndpointSlice"),
        };
        match changed {
            Ok(true) => self.resolve(family).map(Ok),
            Ok(false) => None,
            Err(error) => Some(Err(error)),
        }
    }

    fn resolve(&self, family: AddressFamily) -> Option<ServiceEndpointSnapshot> {
        let services = self.services.current()?;
        let slices = self.slices.current()?;
        let mut by_service: BTreeMap<&str, Vec<EndpointSlice>> = BTreeMap::new();
        for slice in slices.values() {
            if let Some(owner) = slice
                .metadata
                .labels
                .as_ref()
                .and_then(|labels| labels.get(SERVICE_NAME_LABEL))
                .filter(|name| services.contains_key(*name))
            {
                by_service
                    .entry(owner.as_str())
                    .or_default()
                    .push(slice.clone());
            }
        }

        Some(
            services
                .iter()
                .filter(|(_, service)| service.metadata.deletion_timestamp.is_none())
                .map(|(name, service)| {
                    let resolution = match parse_service(service) {
                        Ok(binding) => resolve_endpoints(
                            &binding,
                            by_service.get(name.as_str()).map_or(&[], Vec::as_slice),
                            family,
                        ),
                        Err(error) => EndpointResolution {
                            endpoints: Vec::new(),
                            diagnostics: vec![error],
                        },
                    };
                    (name.clone(), resolution)
                })
                .collect(),
        )
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
