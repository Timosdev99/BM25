use bm25::Bm25;

fn main() {
    let corpus: Vec<Vec<String>> = vec![
        vec![
            "the", "quick", "brown", "fox", "jumps", "over", "the", "lazy", "dog",
        ],
        vec!["the", "lazy", "dog", "sleeps", "all", "day"],
        vec!["fox", "dog", "quick", "rust", "programming"],
        vec!["rust", "is", "fast", "safe", "and", "concurrent"],
        vec!["the", "brown", "dog", "is", "lazy", "and", "sleeps"],
        vec![
            "bm25", "is", "a", "ranking", "function", "used", "in", "search",
        ],
        vec!["information", "retrieval", "with", "rust", "and", "bm25"],
    ]
    .into_iter()
    .map(|doc| doc.into_iter().map(|s| s.to_string()).collect())
    .collect();

    let bm25 = Bm25::new(&corpus, 1.2, 0.75);

    println!(
        "indexed {} docs, vocab size: {}\n",
        bm25.doc_count(),
        bm25.vocab_size()
    );

    let query = &["rust", "fast", "bm25"];
    println!("query: {:?}\n", query);

    let results = bm25.search_with_docs(&corpus, query, 5);

    for (rank, (doc_id, score, terms)) in results.iter().enumerate() {
        println!(
            "#{rank}  doc={doc_id}  score={score:.4}  ->  {}",
            terms.join(" ")
        );
    }
}
