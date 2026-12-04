# Vector index of arXiv computer-science papers (cs.*, stat.ML) for the Paper Finder vector search.
# Contents: emb_i8.npy (int8 embeddings, bge-small-en-v1.5 of "title. abstract"), emb_scale.npy, docs.tsv
# (arXiv id, first-version date, title) and VERSION. No abstracts: the agent fetches them from arXiv when needed.
#
# Build (context = the compact index folder, made with `python -m paperfinder.dense compact <full> <out>`):
#   docker buildx build -f docker/index.Dockerfile -t ghcr.io/<owner>/paperfinder-index:<tag> data_ext/arxiv_dense_i8
# Use: the default command copies the index into a volume mounted at /target (only when its VERSION differs):
#   docker run --rm -v pf-index:/target ghcr.io/<owner>/paperfinder-index:latest
FROM busybox:1.36
COPY . /index/
CMD ["sh", "-c", "if cmp -s /index/VERSION /target/VERSION; then echo \"[paperfinder-index] up to date: $(cat /index/VERSION)\"; else cp /index/emb_i8.npy /index/emb_scale.npy /index/docs.tsv /target/ && cp /index/VERSION /target/ && echo \"[paperfinder-index] installed: $(cat /index/VERSION)\"; fi"]
