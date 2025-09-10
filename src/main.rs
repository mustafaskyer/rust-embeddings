pub use embedder::Embedder;
mod embedder;
fn main() {
    let documents = vec![
        "hi",
        "The giant panda (Ailuropoda melanoleuca), sometimes called a panda bear, is a bear species endemic to China.",
        "panda is animal",
        "i dont know",
        "kind of mammal",
    ];
    let embeder = Embedder::new().unwrap();
    // let embedResults = embeder.embedDocs(clonedDocs).unwrap();
    // println!("embedResults: {:?}", embedResults.len());

    let query = "panda";
    let rerankResults = embeder.rerank(query, documents).unwrap();
    println!("rerankResults: {:?}", rerankResults);
}
