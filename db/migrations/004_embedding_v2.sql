-- Second embedding column (docs/plans/hybrid-retrieval.md, Phase 4).
--
-- Additive only: the existing `embedding` column, its indexes and every query
-- using it are untouched, so applying this migration changes nothing the
-- running API does. `embedding_v2` is filled by
-- jobs/ingest/backfill_embeddings.py, and the API searches it only once
-- EMBEDDING_MODEL names the model it was built with. Rolling back is setting
-- EMBEDDING_MODEL back; the old vectors stay in place.

ALTER TABLE codebook_variables ADD COLUMN IF NOT EXISTS embedding_v2 vector(768);
ALTER TABLE sections ADD COLUMN IF NOT EXISTS embedding_v2 vector(768);

CREATE INDEX IF NOT EXISTS codebook_variables_embedding_v2_idx
    ON codebook_variables USING hnsw (embedding_v2 vector_cosine_ops);
CREATE INDEX IF NOT EXISTS sections_embedding_v2_idx
    ON sections USING hnsw (embedding_v2 vector_cosine_ops);

-- Which model filled each vector column. Vectors from two models are both
-- 768 numbers, so nothing else in the database can tell them apart; the API
-- checks this table at startup and refuses to search a column filled by a
-- different model than EMBEDDING_MODEL, because that returns plausible
-- nonsense rather than an error.
CREATE TABLE IF NOT EXISTS embedding_columns (
    column_name text PRIMARY KEY,
    model       text NOT NULL,
    filled_at   timestamptz NOT NULL DEFAULT now()
);

INSERT INTO embedding_columns (column_name, model)
VALUES ('embedding', 'sentence-transformers/all-mpnet-base-v2')
ON CONFLICT (column_name) DO NOTHING;
