use async_trait::async_trait;

use super::responses::{ResponseChain, ResponseId, ResponseStorage, Result, StoredResponse};

/// No-op implementation of response storage (does nothing)
pub struct NoOpResponseStorage;

impl NoOpResponseStorage {
    pub fn new() -> Self {
        Self
    }
}

impl Default for NoOpResponseStorage {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl ResponseStorage for NoOpResponseStorage {
    async fn store_response(&self, response: StoredResponse) -> Result<ResponseId> {
        Ok(response.id)
    }

    async fn get_response(&self, _response_id: &ResponseId) -> Result<Option<StoredResponse>> {
        Ok(None)
    }

    async fn delete_response(&self, _response_id: &ResponseId) -> Result<()> {
        Ok(())
    }

    async fn get_response_chain(
        &self,
        _response_id: &ResponseId,
        _max_depth: Option<usize>,
    ) -> Result<ResponseChain> {
        Ok(ResponseChain::new())
    }

    async fn list_user_responses(
        &self,
        _user: &str,
        _limit: Option<usize>,
    ) -> Result<Vec<StoredResponse>> {
        Ok(Vec::new())
    }

    async fn delete_user_responses(&self, _user: &str) -> Result<usize> {
        Ok(0)
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[tokio::test]
    async fn acknowledges_the_supplied_id_without_retaining_history() {
        let store = NoOpResponseStorage::new();
        let mut response = StoredResponse::new("hello".into(), "world".into(), None);
        response.user = Some("alice".into());
        let id = response.id.clone();
        assert_eq!(store.store_response(response).await.unwrap(), id);
        assert!(store.get_response(&id).await.unwrap().is_none());
        assert!(store
            .get_response_chain(&id, None)
            .await
            .unwrap()
            .responses
            .is_empty());
        assert!(store
            .list_user_responses("alice", None)
            .await
            .unwrap()
            .is_empty());
        assert_eq!(store.delete_user_responses("alice").await.unwrap(), 0);
        store.delete_response(&id).await.unwrap();
    }
}
