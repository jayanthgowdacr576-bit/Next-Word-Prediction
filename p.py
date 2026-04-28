import re
import math
from collections import defaultdict, Counter


# ─────────────────────────────────────────────
# 1. TEXT PREPROCESSING
# ─────────────────────────────────────────────

def preprocess(text: str) -> list:
    """Lowercase, remove punctuation, tokenize."""
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = text.split()
    return tokens


def build_vocabulary(tokens: list) -> set:
    """Return the unique set of words."""
    return set(tokens)


# ─────────────────────────────────────────────
# 2. N-GRAM MODEL
# ─────────────────────────────────────────────

class NGramModel:
    """
    N-gram language model with Laplace smoothing and bigram backoff.

    Parameters
    ----------
    n : int
        Order of the n-gram (2=bigram, 3=trigram, etc.)
    """

    def __init__(self, n: int = 3):
        self.n = n
        self.ngram_counts: dict = defaultdict(Counter)   # context -> {word: count}
        self.context_counts: Counter = Counter()          # context -> total count
        self.vocab: set = set()
        self.tokens: list = []

    # ── Training ──────────────────────────────

    def train(self, corpus: str):
        """Train the model on a raw text corpus."""
        self.tokens = preprocess(corpus)
        self.vocab = build_vocabulary(self.tokens)

        for i in range(len(self.tokens) - self.n + 1):
            context = tuple(self.tokens[i : i + self.n - 1])
            word    = self.tokens[i + self.n - 1]
            self.ngram_counts[context][word] += 1
            self.context_counts[context]     += 1

        print(f"[NGramModel] n={self.n} | vocab={len(self.vocab):,} | "
              f"unique contexts={len(self.ngram_counts):,} | "
              f"tokens={len(self.tokens):,}")

    # ── Probability ───────────────────────────

    def probability(self, word: str, context: tuple, smooth: bool = True) -> float:
        """
        P(word | context) with optional Laplace smoothing.
        """
        V = len(self.vocab)
        count_w = self.ngram_counts[context].get(word, 0)
        count_c = self.context_counts.get(context, 0)

        if smooth:
            return (count_w + 1) / (count_c + V)
        else:
            return count_w / count_c if count_c > 0 else 0.0

    # ── Prediction ────────────────────────────

    def predict(self, text: str, top_k: int = 5) -> list[tuple[str, float]]:
        """
        Predict top-k next words given input text.
        Uses backoff from full (n-1)-gram context to shorter contexts.
        """
        tokens = preprocess(text)
        if not tokens:
            return []

        # Try progressively shorter contexts (backoff)
        for length in range(self.n - 1, 0, -1):
            context = tuple(tokens[-length:])
            if context in self.ngram_counts:
                candidates = self.ngram_counts[context]
                total = self.context_counts[context]
                results = [
                    (word, count / total)
                    for word, count in candidates.items()
                ]
                results.sort(key=lambda x: x[1], reverse=True)
                return results[:top_k]

        return []  # No context match found

    # ── Perplexity ────────────────────────────

    def perplexity(self, test_text: str) -> float:
        """
        Compute perplexity of the model on test text.
        Lower perplexity = better model fit.
        """
        tokens = preprocess(test_text)
        if len(tokens) < self.n:
            return float("inf")

        log_prob_sum = 0.0
        count = 0

        for i in range(self.n - 1, len(tokens)):
            context = tuple(tokens[i - (self.n - 1) : i])
            word    = tokens[i]
            p = self.probability(word, context, smooth=True)
            log_prob_sum += math.log2(p)
            count += 1

        return 2 ** (-log_prob_sum / count)

    # ── Stats ─────────────────────────────────

    def stats(self) -> dict:
        return {
            "n": self.n,
            "vocabulary_size": len(self.vocab),
            "unique_contexts": len(self.ngram_counts),
            "total_tokens": len(self.tokens),
        }


# ─────────────────────────────────────────────
# 3. INTERACTIVE DEMO
# ─────────────────────────────────────────────

SAMPLE_CORPUS = """
Natural language processing is a subfield of computer science artificial intelligence
and computational linguistics concerned with the interactions between computers and human language.
The goal of natural language processing is to enable computers to understand and generate human language.
Machine learning has transformed natural language processing with deep learning models.
The transformer architecture has become the dominant approach in natural language processing.
Word embeddings represent words as dense vectors in a high dimensional semantic space.
Language models predict the next word given the previous words in the sequence.
Text classification sentiment analysis machine translation and question answering are common tasks.
The attention mechanism allows the model to focus on relevant parts of the input.
Recurrent neural networks were widely used before transformers became popular.
Large language models are trained on massive corpora containing billions of tokens.
The probability of a word given its context is estimated from training data statistics.
N-gram models are simple statistical language models that count word sequences.
Bigram models consider only the previous word while trigram models use two previous words.
Higher order n-gram models capture more context but require exponentially more data.
Smoothing techniques prevent zero probabilities for unseen word combinations.
Laplace smoothing adds one to all counts to handle unseen n-grams.
Perplexity is the standard metric for evaluating language model performance.
A language model with lower perplexity fits the test data better.
Text generation can be done by repeatedly sampling the next word from the model.
The vocabulary of a language model includes all unique words seen during training.
Out of vocabulary words are typically replaced with a special unknown token.
Tokenization splits raw text into individual words or subword units for processing.
Preprocessing steps include lowercasing removing punctuation and handling special characters.
The training corpus should be large diverse and representative of the target domain.
"""

def run_demo():
    print("=" * 60)
    print("   NEXT WORD PREDICTION SYSTEM — NLP Demo")
    print("=" * 60)

    # Train models of different orders
    models = {}
    for n in [2, 3, 4]:
        m = NGramModel(n=n)
        m.train(SAMPLE_CORPUS)
        models[n] = m

    print()

    # Test phrases
    test_inputs = [
        "natural language",
        "machine learning has",
        "the attention mechanism",
        "language models predict the next",
        "transformer architecture has become",
    ]

    for phrase in test_inputs:
        print(f"Input : \"{phrase}\"")
        for n, model in models.items():
            preds = model.predict(phrase, top_k=5)
            label = f"  {n}-gram"
            if preds:
                formatted = ", ".join(f"{w} ({p:.2f})" for w, p in preds)
                print(f"{label:10s}: {formatted}")
            else:
                print(f"{label:10s}: (no prediction)")
        print()

    # Perplexity
    test_sentence = "natural language processing is a field of artificial intelligence"
    print(f"Test sentence: \"{test_sentence}\"")
    for n, model in models.items():
        pp = model.perplexity(test_sentence)
        print(f"  {n}-gram perplexity: {pp:.2f}")
    print()

    # Text generation
    print("Text generation (trigram, greedy):")
    seed = "natural language"
    generated = seed.split()
    model = models[3]
    for _ in range(15):
        preds = model.predict(" ".join(generated), top_k=1)
        if not preds:
            break
        generated.append(preds[0][0])
    print(" ".join(generated))
    print()

    # Model stats
    print("Model statistics:")
    for n, model in models.items():
        s = model.stats()
        print(f"  {n}-gram: vocab={s['vocabulary_size']}, "
              f"contexts={s['unique_contexts']}, "
              f"tokens={s['total_tokens']}")


# ─────────────────────────────────────────────
# 4. INTERACTIVE PROMPT LOOP
# ─────────────────────────────────────────────

def interactive_mode():
    """Run a simple REPL for next-word prediction."""
    print("\n" + "=" * 60)
    print("  Interactive Mode  (type 'quit' to exit)")
    print("=" * 60)

    model = NGramModel(n=3)
    model.train(SAMPLE_CORPUS)
    print("Trigram model ready.\n")

    while True:
        try:
            user_input = input("Enter text: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if user_input.lower() in ("quit", "exit", "q"):
            break
        if not user_input:
            continue
        preds = model.predict(user_input, top_k=5)
        if preds:
            print("Predictions:")
            for i, (word, prob) in enumerate(preds, 1):
                bar = "█" * int(prob * 30)
                print(f"  {i}. {word:<20s} {prob:.3f}  {bar}")
        else:
            print("  No predictions found for this context.")
        print()


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    run_demo()
    interactive_mode()