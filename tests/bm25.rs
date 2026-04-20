use bm25::Bm25;

fn make_corpus() -> Vec<Vec<String>> {
    vec![
        vec!["the", "quick", "brown", "fox", "jumps"],
        vec!["the", "lazy", "dog", "sleeps"],
        vec!["fox", "dog", "quick", "rust"],
        vec!["rust", "is", "fast", "and", "safe"],
        vec!["the", "brown", "dog", "is", "lazy"],
    ]
    .into_iter()
    .map(|doc| doc.into_iter().map(|s| s.to_string()).collect())
    .collect()
}

#[test]
fn test_basic_ranking() {
    let corpus = make_corpus();
    let bm25 = Bm25::new(&corpus, 1.2, 0.75);
    let results = bm25.search(&["fox", "quick"], 3);

    assert!(!results.is_empty());
    let top_ids: Vec<usize> = results.iter().map(|(id, _)| *id).collect();
    assert!(top_ids.contains(&0) || top_ids.contains(&2));
}

#[test]
fn test_unknown_term_no_panic() {
    let corpus = make_corpus();
    let bm25 = Bm25::new(&corpus, 1.2, 0.75);
    let results = bm25.search(&["nonexistent_term_xyz"], 5);
    assert!(results.is_empty());
}

#[test]
fn test_top_k_respected() {
    let corpus = make_corpus();
    let bm25 = Bm25::new(&corpus, 1.2, 0.75);
    let results = bm25.search(&["the", "dog"], 2);
    assert!(results.len() <= 2);
}

#[test]
fn test_scores_descending() {
    let corpus = make_corpus();
    let bm25 = Bm25::new(&corpus, 1.2, 0.75);
    let results = bm25.search(&["rust", "fast"], 5);
    for window in results.windows(2) {
        assert!(window[0].1 >= window[1].1);
    }
}

#[test]
fn test_vocab_size() {
    let corpus = make_corpus();
    let bm25 = Bm25::new(&corpus, 1.2, 0.75);
    assert!(bm25.vocab_size() > 0);
}
