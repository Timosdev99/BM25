use std::collections::HashMap;

#[derive(Default)]
struct Interner {
    arena: Vec<u8>,
    map: HashMap<String, TermId>,
    offsets: Vec<(usize, usize)>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct TermId(u32);

impl Interner {
    fn intern(&mut self, term: &str) -> TermId {
        if let Some(&id) = self.map.get(term) {
            return id;
        }
        let id = TermId(self.offsets.len() as u32);
        let start = self.arena.len();
        self.arena.extend_from_slice(term.as_bytes());
        self.offsets.push((start, term.len()));
        self.map.insert(term.to_string(), id);
        id
    }

    #[inline]
    fn resolve(&self, id: TermId) -> &str {
        let (start, len) = self.offsets[id.0 as usize];
        std::str::from_utf8(&self.arena[start..start + len]).unwrap()
    }
}

#[derive(Clone, Debug)]
struct Posting {
    doc_id: u32,
    tf: u32,
}

pub struct Bm25 {
    interner: Interner,
    postings: Vec<Vec<Posting>>,
    len_norm: Vec<f32>,
    idf: Vec<f32>,
    doc_count: usize,
    k1: f32,
}

impl Bm25 {
    pub fn new(corpus: &[Vec<String>], k1: f32, b: f32) -> Self {
        let mut interner = Interner::default();
        let doc_count = corpus.len();
        let mut doc_lengths: Vec<usize> = Vec::with_capacity(doc_count);
        let mut per_doc_tf: Vec<HashMap<TermId, u32>> = Vec::with_capacity(doc_count);

        for doc in corpus {
            doc_lengths.push(doc.len());
            let mut tf: HashMap<TermId, u32> = HashMap::with_capacity(doc.len());
            for term in doc {
                let id = interner.intern(term);
                *tf.entry(id).or_insert(0) += 1;
            }
            per_doc_tf.push(tf);
        }

        let total_len: usize = doc_lengths.iter().sum();
        let avg_dl = if doc_count == 0 {
            1.0
        } else {
            total_len as f32 / doc_count as f32
        };

        let len_norm: Vec<f32> = doc_lengths
            .iter()
            .map(|&dl| k1 * (1.0 - b + b * dl as f32 / avg_dl))
            .collect();

        let vocab_size = interner.offsets.len();
        let mut postings: Vec<Vec<Posting>> = vec![Vec::new(); vocab_size];
        let mut df: Vec<u32> = vec![0u32; vocab_size];

        for (doc_id, tf_map) in per_doc_tf.iter().enumerate() {
            for (&term_id, &tf) in tf_map {
                df[term_id.0 as usize] += 1;
                postings[term_id.0 as usize].push(Posting {
                    doc_id: doc_id as u32,
                    tf,
                });
            }
        }

        for list in &mut postings {
            list.sort_unstable_by_key(|p| p.doc_id);
        }

        let idf: Vec<f32> = df
            .iter()
            .map(|&d| {
                let n = doc_count as f32;
                let d = d as f32;
                ((n - d + 0.5) / (d + 0.5) + 1.0).ln()
            })
            .collect();

        Bm25 {
            interner,
            postings,
            len_norm,
            idf,
            doc_count,
            k1,
        }
    }

    #[inline]
    fn term_score(&self, term_id: TermId, tf: f32, doc_id: usize) -> f32 {
        let idf = self.idf[term_id.0 as usize];
        let numerator = tf * (self.k1 + 1.0);
        let denominator = tf + self.len_norm[doc_id];
        idf * (numerator / denominator)
    }

    pub fn search(&self, query: &[&str], top_k: usize) -> Vec<(usize, f32)> {
        let mut scores: Vec<f32> = vec![0.0; self.doc_count];

        for &term_str in query {
            let term_id = match self.interner.map.get(term_str) {
                Some(&id) => id,
                None => continue,
            };
            for posting in &self.postings[term_id.0 as usize] {
                let doc_id = posting.doc_id as usize;
                scores[doc_id] += self.term_score(term_id, posting.tf as f32, doc_id);
            }
        }

        let mut results: Vec<(usize, f32)> = scores
            .iter()
            .enumerate()
            .filter(|&(_, s)| *s > 0.0)
            .map(|(id, &s)| (id, s))
            .collect();

        if results.len() > top_k {
            results.select_nth_unstable_by(top_k, |a, b| b.1.partial_cmp(&a.1).unwrap());
            results.truncate(top_k);
        }

        results.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        results
    }

    pub fn search_with_docs<'a>(
        &self,
        corpus: &'a [Vec<String>],
        query: &[&str],
        top_k: usize,
    ) -> Vec<(usize, f32, &'a [String])> {
        self.search(query, top_k)
            .into_iter()
            .map(|(id, score)| (id, score, corpus[id].as_slice()))
            .collect()
    }

    pub fn vocab_size(&self) -> usize {
        self.interner.offsets.len()
    }

    pub fn doc_count(&self) -> usize {
        self.doc_count
    }

    pub fn resolve_term_for_debug(&self, idx: usize) -> Option<&str> {
        if idx >= self.interner.offsets.len() {
            return None;
        }
        Some(self.interner.resolve(TermId(idx as u32)))
    }
}
