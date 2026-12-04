"""initial schema: documents, chunks, ingestion_stages

Revision ID: 0001
Revises:
Create Date: 2026-12-03
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0001"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = ("kgrag",)
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "documents",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("tenant_id", sa.Text(), nullable=False),
        sa.Column("filename", sa.Text(), nullable=False),
        sa.Column("file_hash", sa.Text(), server_default="", nullable=False),
        sa.Column("file_size_bytes", sa.BigInteger(), nullable=False),
        sa.Column("total_pages", sa.Integer(), server_default="0", nullable=False),
        sa.Column("total_chunks", sa.Integer(), server_default="0", nullable=False),
        sa.Column("entities_extracted", sa.Integer(), server_default="0", nullable=False),
        sa.Column("relationships_extracted", sa.Integer(), server_default="0", nullable=False),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("uploaded_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("processed_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id", name="documents_pkey"),
        sa.CheckConstraint("status in ('processing', 'completed', 'failed')", name="documents_status_check"),
    )
    op.create_index("documents_tenant_id_uploaded_at_idx", "documents", ["tenant_id", "uploaded_at"])

    op.create_table(
        "chunks",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("tenant_id", sa.Text(), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("page_number", sa.Integer(), server_default="0", nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("token_count", sa.Integer(), nullable=True),
        sa.PrimaryKeyConstraint("id", name="chunks_pkey"),
        sa.ForeignKeyConstraint(["document_id"], ["documents.id"], name="chunks_document_id_fkey",
                                ondelete="CASCADE"),
    )
    op.create_index("chunks_document_id_chunk_index_idx", "chunks", ["document_id", "chunk_index"])

    op.create_table(
        "ingestion_stages",
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("stage", sa.Text(), nullable=False),
        sa.Column("tenant_id", sa.Text(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("document_id", "stage", name="ingestion_stages_pkey"),
        sa.ForeignKeyConstraint(["document_id"], ["documents.id"], name="ingestion_stages_document_id_fkey",
                                ondelete="CASCADE"),
        sa.CheckConstraint("stage in ('parse', 'chunk', 'embed', 'extract')", name="ingestion_stages_stage_check"),
        sa.CheckConstraint("status in ('pending', 'running', 'done', 'failed', 'skipped')",
                           name="ingestion_stages_status_check"),
    )


def downgrade() -> None:
    op.drop_table("ingestion_stages")
    op.drop_index("chunks_document_id_chunk_index_idx", table_name="chunks")
    op.drop_table("chunks")
    op.drop_index("documents_tenant_id_uploaded_at_idx", table_name="documents")
    op.drop_table("documents")
