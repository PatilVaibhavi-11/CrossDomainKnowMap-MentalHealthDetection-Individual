from sentence_transformers import SentenceTransformer, util
 
# Load the model
model = SentenceTransformer('all-MiniLM-L6-v2')
 
sentences = [
    "Tim Berners-Lee invented the World Wide Web in 1989.",
    "The printing press was invented by Johannes Gutenberg in the 15th century.",
    "Nikola Tesla contributed to the development of alternating current electricity.",
    "Quantum computing aims to revolutionize data processing using quantum bits.",
    "The James Webb Space Telescope was launched to explore distant galaxies.",
    "The Large Hadron Collider helped discover the Higgs boson particle in 2012.",
    "Rosalind Franklin's work was crucial to discovering the DNA double helix structure.",
    "Thomas Edison invented the phonograph and improved the electric light bulb.",
    "Stephen Hawking advanced the understanding of black holes.",
    "Alexander Fleming discovered penicillin in 1928.",
    "Artificial Intelligence connects multiple disciplines.",
    "Machine Learning is a branch of AI.",
    "The theory of relativity revolutionized physics.",
    "Elon Musk founded SpaceX to explore space."
]
 
# Encode sentences
embeddings = model.encode(sentences, convert_to_tensor=True)
 
# Example query
query = "Who discoved penicillin?"
query_embedding = model.encode(query, convert_to_tensor=True)
 
# Compute cosine similarity
cosine_scores = util.cos_sim(query_embedding, embeddings)
 
# Rank results
for i, score in enumerate(cosine_scores[0]):
    print(f"{sentences[i]} --> Score: {score:.3f}")