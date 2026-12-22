use super::*;
use http::{Request, Response, Uri};
use kube::client::Body;
use serde_json::{json, Value};
use tokio::{
    sync::{mpsc, oneshot},
    time::{timeout, Duration},
};

type Reply = oneshot::Sender<Response<Body>>;
type Requests = mpsc::UnboundedReceiver<(Uri, Reply)>;
type Snapshots =
    mpsc::UnboundedReceiver<Result<ServiceEndpointSnapshot, ServiceEndpointWatchError>>;

const SELECTOR: &str = "router.vllm.ai/discovery=enabled";

struct MockApi {
    services: Requests,
    slices: Requests,
}

impl MockApi {
    fn start() -> (Self, Snapshots) {
        let (service_tx, services) = mpsc::unbounded_channel();
        let (slice_tx, slices) = mpsc::unbounded_channel();
        let transport = tower::service_fn(move |request: Request<Body>| {
            assert_eq!(request.method(), "GET");
            let tx = match request.uri().path() {
                "/api/v1/namespaces/inference/services" => &service_tx,
                "/apis/discovery.k8s.io/v1/namespaces/inference/endpointslices" => &slice_tx,
                path => panic!("unexpected request path: {path}"),
            };
            let (reply, response) = oneshot::channel();
            tx.send((request.uri().clone(), reply)).unwrap();
            response
        });
        let client = Client::new(transport, "default");
        let (snapshot_tx, snapshots) = mpsc::unbounded_channel();
        tokio::spawn(async move {
            let updates =
                watch_service_endpoints(client, "inference", SELECTOR, AddressFamily::Ipv4);
            futures::pin_mut!(updates);
            while let Some(update) = updates.next().await {
                if snapshot_tx.send(update).is_err() {
                    return;
                }
            }
        });
        (Self { services, slices }, snapshots)
    }

    async fn service(&mut self, watch: bool) -> Reply {
        Self::next(&mut self.services, watch, None, Some(SELECTOR)).await
    }

    async fn slice(&mut self, watch: bool, page: Option<&str>) -> Reply {
        Self::next(&mut self.slices, watch, page, None).await
    }

    async fn next(
        requests: &mut Requests,
        watch: bool,
        page: Option<&str>,
        selector: Option<&str>,
    ) -> Reply {
        let (uri, reply) = receive(requests).await;
        let params: BTreeMap<_, _> =
            url::form_urlencoded::parse(uri.query().unwrap_or("").as_bytes())
                .into_owned()
                .collect();
        assert_eq!(
            params.get("watch").map(String::as_str),
            watch.then_some("true"),
            "{uri}"
        );
        assert_eq!(params.get("continue").map(String::as_str), page, "{uri}");
        assert_eq!(
            params.get("labelSelector").map(String::as_str),
            selector,
            "{uri}"
        );
        reply
    }
}

async fn receive<T>(queue: &mut mpsc::UnboundedReceiver<T>) -> T {
    timeout(Duration::from_secs(20), queue.recv())
        .await
        .expect("timed out waiting for watch activity")
        .expect("watch activity channel closed")
}

fn respond(reply: Reply, status: u16, body: Value) {
    let body = Body::from(format!("{body}\n").into_bytes());
    reply
        .send(Response::builder().status(status).body(body).unwrap())
        .unwrap();
}

fn list(reply: Reply, resource: &str, rv: &str, page: Option<&str>, items: &[Value]) {
    let api_version = if resource == "Service" {
        "v1"
    } else {
        "discovery.k8s.io/v1"
    };
    respond(
        reply,
        200,
        json!({
            "apiVersion":api_version, "kind":format!("{resource}List"),
            "metadata":{"resourceVersion":rv, "continue":page}, "items":items
        }),
    );
}

fn service(uid: &str, rv: &str) -> Value {
    json!({
        "apiVersion":"v1", "kind":"Service",
        "metadata":{
            "namespace":"inference", "name":"chat", "uid":uid, "resourceVersion":rv,
            "annotations":{"router.vllm.ai/model-id":"chat-model","router.vllm.ai/inference-port":"http"}
        },
        "spec":{"selector":{"app":"chat"},"ports":[{"name":"http","port":80}]}
    })
}

fn slice(name: &str, service_uid: &str, rv: &str) -> Value {
    json!({
        "apiVersion":"discovery.k8s.io/v1", "kind":"EndpointSlice",
        "metadata":{
            "namespace":"inference", "name":name, "uid":format!("{name}-uid"), "resourceVersion":rv,
            "labels":{
                "kubernetes.io/service-name":"chat",
                "endpointslice.kubernetes.io/managed-by":"endpointslice-controller.k8s.io"
            },
            "ownerReferences":[{"apiVersion":"v1","kind":"Service","name":"chat","uid":service_uid,"controller":true}]
        },
        "addressType":"IPv4", "ports":[{"name":"http","port":8000}],
        "endpoints":[{"addresses":["10.2.0.1"],"targetRef":{"kind":"Pod","name":"chat-pod","uid":"pod-uid"}}]
    })
}

fn status(code: u16, reason: &str) -> Value {
    json!({"apiVersion":"v1","kind":"Status","status":"Failure","code":code,"reason":reason,"message":reason})
}

fn event(reply: Reply, kind: &str, object: Value) {
    respond(reply, 200, json!({"type":kind,"object":object}));
}

fn assert_endpoint(snapshot: ServiceEndpointSnapshot, uid: &str) {
    let chat = &snapshot["chat"];
    assert!(chat.diagnostics.is_empty(), "{:?}", chat.diagnostics);
    assert_eq!(chat.endpoints.len(), 1);
    assert_eq!(chat.endpoints[0].address.to_string(), "10.2.0.1:8000");
    assert_eq!(chat.endpoints[0].pod_uid, "pod-uid");
    assert_eq!(chat.endpoints[0].service.uid, uid);
    assert_eq!(chat.endpoints[0].service.model_id, "chat-model");
}

#[tokio::test(start_paused = true)]
async fn resolves_after_both_lists_and_uses_all_slices() {
    let (mut api, mut snapshots) = MockApi::start();

    list(
        api.slice(false, None).await,
        "EndpointSlice",
        "1",
        None,
        &[slice("a", "svc-1", "1"), slice("b", "svc-1", "1")],
    );
    let slice_watch = api.slice(true, None).await;
    assert!(
        snapshots.try_recv().is_err(),
        "Services have not listed yet"
    );
    list(
        api.service(false).await,
        "Service",
        "1",
        None,
        &[service("svc-1", "1")],
    );
    assert_endpoint(receive(&mut snapshots).await.unwrap(), "svc-1");
    let service_watch = api.service(true).await;

    event(slice_watch, "DELETED", slice("a", "svc-1", "2"));
    assert_endpoint(receive(&mut snapshots).await.unwrap(), "svc-1");
    let slice_watch = api.slice(true, None).await;

    event(service_watch, "DELETED", service("svc-1", "2"));
    assert!(receive(&mut snapshots).await.unwrap().is_empty());

    // The old Slice cannot populate the new same-name Service.
    event(api.service(true).await, "ADDED", service("svc-2", "3"));
    let snapshot = receive(&mut snapshots).await.unwrap();
    assert!(snapshot["chat"].endpoints.is_empty());
    assert!(!snapshot["chat"].diagnostics.is_empty());
    let _service_watch = api.service(true).await;

    event(slice_watch, "MODIFIED", slice("b", "svc-2", "3"));
    assert_endpoint(receive(&mut snapshots).await.unwrap(), "svc-2");
}

#[tokio::test(start_paused = true)]
async fn discards_partial_relist_and_publishes_successful_empty_list() {
    let (mut api, mut snapshots) = MockApi::start();
    list(
        api.service(false).await,
        "Service",
        "1",
        None,
        &[service("svc-1", "1")],
    );
    let service_watch = api.service(true).await;
    list(
        api.slice(false, None).await,
        "EndpointSlice",
        "1",
        None,
        &[slice("a", "svc-1", "1")],
    );
    assert_endpoint(receive(&mut snapshots).await.unwrap(), "svc-1");

    let watch = api.slice(true, None).await;
    let expired_at = Instant::now();
    event(watch, "ERROR", status(410, "Gone"));
    let error = receive(&mut snapshots).await.unwrap_err();
    assert_eq!(error.resource, "EndpointSlice");

    let first_page = api.slice(false, None).await;
    assert_eq!(expired_at.elapsed(), Duration::from_secs(1));
    list(
        first_page,
        "EndpointSlice",
        "2",
        Some("page2"),
        &[slice("staged", "svc-1", "2")],
    );
    let second_page = api.slice(false, Some("page2")).await;

    // A live Service change while the Slice relist is incomplete cannot
    // produce a snapshot. The next HTTP WATCH request is a processing barrier.
    event(service_watch, "MODIFIED", service("svc-1", "2"));
    let _service_watch = api.service(true).await;
    assert!(snapshots.try_recv().is_err());

    let failed_at = Instant::now();
    respond(second_page, 500, status(500, "InternalError"));
    let error = receive(&mut snapshots).await.unwrap_err();
    assert_eq!(error.resource, "EndpointSlice");

    let retry = api.slice(false, None).await;
    assert_eq!(failed_at.elapsed(), Duration::from_secs(2));
    list(retry, "EndpointSlice", "3", None, &[]);
    let snapshot = receive(&mut snapshots).await.unwrap();
    assert!(snapshot["chat"].endpoints.is_empty());
    assert!(snapshot["chat"].diagnostics.is_empty());
    let slice_watch = api.slice(true, None).await;

    event(slice_watch, "ADDED", slice("new", "svc-1", "4"));
    assert_endpoint(receive(&mut snapshots).await.unwrap(), "svc-1");

    let watch = api.slice(true, None).await;
    let expired_at = Instant::now();
    event(watch, "ERROR", status(410, "Gone"));
    assert_eq!(
        receive(&mut snapshots).await.unwrap_err().resource,
        "EndpointSlice"
    );
    let _retry = api.slice(false, None).await;
    assert_eq!(expired_at.elapsed(), Duration::from_secs(1));
}
