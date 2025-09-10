use fastembed::{
    EmbeddingModel, ImageEmbedding, ImageEmbeddingModel, ImageInitOptions, ModelInfo,
    RerankInitOptions, RerankerModel, TextEmbedding, TextRerank,
};

pub struct Embedder {
    text_embedding: TextEmbedding,
    image_embedding: ImageEmbedding,
    rerank_embedding: TextRerank,
}

impl Embedder {
    pub fn new() -> Result<Embedder, anyhow::Error> {
        let text_embedding = TextEmbedding::try_new(Default::default())?;
        let image_embedding =
            ImageEmbedding::try_new(ImageInitOptions::new(ImageEmbeddingModel::ClipVitB32))?;
        let rerank_embedding =
            TextRerank::try_new(RerankInitOptions::new(RerankerModel::BGERerankerBase))?;
        Ok(Embedder {
            text_embedding: text_embedding,
            image_embedding: image_embedding,
            rerank_embedding: rerank_embedding,
        })
    }
    pub fn list(self) -> Vec<ModelInfo<EmbeddingModel>> {
        let models_list = TextEmbedding::list_supported_models();
        models_list
    }

    pub fn embedDocs(self, documents: Vec<&str>) -> Result<Vec<Vec<f32>>, anyhow::Error> {
        let mut model = self.text_embedding;
        let embeddings = model.embed(documents, None)?;
        Ok(embeddings)
    }

    pub fn embedImages(self, images: Vec<&str>) -> Result<Vec<Vec<f32>>, anyhow::Error> {
        let mut model = self.image_embedding;
        let embeddings = model.embed(images, None)?;
        Ok(embeddings)
    }

    pub fn rerank(
        self,
        query: &str,
        documents: Vec<&str>,
    ) -> Result<Vec<fastembed::RerankResult>, anyhow::Error> {
        let mut model = self.rerank_embedding;
        let results = model.rerank(query, documents, true, None)?;
        Ok(results)
    }
}
