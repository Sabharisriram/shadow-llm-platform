"""initial tables

Revision ID: 6cd4a1ddf6af
Revises:
Create Date: 2026-06-13 00:00:00.000000

"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = '6cd4a1ddf6af'
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        'experiments',
        sa.Column('id', sa.Uuid(as_uuid=True), nullable=False),
        sa.Column('name', sa.String(length=255), nullable=False),
        sa.Column('description', sa.Text(), nullable=True),
        sa.Column('primary_model', sa.String(length=64), nullable=False),
        sa.Column('shadow_model', sa.String(length=64), nullable=False),
        sa.Column('traffic_percent', sa.Float(), nullable=False),
        sa.Column('status', sa.String(length=20), nullable=False),
        sa.Column('success_threshold', sa.Float(), nullable=False),
        sa.Column('start_time', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.Column('end_time', sa.DateTime(timezone=True), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('name'),
    )
    op.create_index(op.f('ix_experiments_status'), 'experiments', ['status'], unique=False)

    op.create_table(
        'shadow_runs',
        sa.Column('id', sa.Uuid(as_uuid=True), nullable=False),
        sa.Column('request_id', sa.String(length=36), nullable=False),
        sa.Column('experiment_id', sa.Uuid(as_uuid=True), nullable=True),
        sa.Column('prompt', sa.Text(), nullable=False),
        sa.Column('primary_output', sa.Text(), nullable=False),
        sa.Column('shadow_output', sa.Text(), nullable=False),
        sa.Column('primary_model', sa.String(length=64), nullable=False),
        sa.Column('shadow_model', sa.String(length=64), nullable=False),
        sa.Column('primary_latency_ms', sa.Float(), nullable=False),
        sa.Column('shadow_latency_ms', sa.Float(), nullable=False),
        sa.Column('latency_delta_ms', sa.Float(), nullable=False),
        sa.Column('primary_input_tokens', sa.Integer(), nullable=False),
        sa.Column('primary_output_tokens', sa.Integer(), nullable=False),
        sa.Column('shadow_input_tokens', sa.Integer(), nullable=False),
        sa.Column('shadow_output_tokens', sa.Integer(), nullable=False),
        sa.Column('primary_cost_usd', sa.Float(), nullable=False),
        sa.Column('shadow_cost_usd', sa.Float(), nullable=False),
        sa.Column('cost_delta_usd', sa.Float(), nullable=False),
        sa.Column('semantic_similarity', sa.Float(), nullable=False),
        sa.Column('lexical_bleu', sa.Float(), nullable=False),
        sa.Column('significant_divergence', sa.Boolean(), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.ForeignKeyConstraint(['experiment_id'], ['experiments.id'], ondelete='SET NULL'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index(op.f('ix_shadow_runs_created_at'), 'shadow_runs', ['created_at'], unique=False)
    op.create_index(op.f('ix_shadow_runs_experiment_id'), 'shadow_runs', ['experiment_id'], unique=False)
    op.create_index(op.f('ix_shadow_runs_request_id'), 'shadow_runs', ['request_id'], unique=False)
    op.create_index(op.f('ix_shadow_runs_significant_divergence'), 'shadow_runs', ['significant_divergence'], unique=False)

    op.create_table(
        'promotion_events',
        sa.Column('id', sa.Uuid(as_uuid=True), nullable=False),
        sa.Column('experiment_id', sa.Uuid(as_uuid=True), nullable=True),
        sa.Column('decision', sa.String(length=20), nullable=False),
        sa.Column('traffic_before', sa.Float(), nullable=False),
        sa.Column('traffic_after', sa.Float(), nullable=False),
        sa.Column('reason', sa.Text(), nullable=False),
        sa.Column('metrics_snapshot', sa.Text(), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.ForeignKeyConstraint(['experiment_id'], ['experiments.id'], ondelete='SET NULL'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index(op.f('ix_promotion_events_created_at'), 'promotion_events', ['created_at'], unique=False)
    op.create_index(op.f('ix_promotion_events_decision'), 'promotion_events', ['decision'], unique=False)
    op.create_index(op.f('ix_promotion_events_experiment_id'), 'promotion_events', ['experiment_id'], unique=False)


def downgrade() -> None:
    op.drop_index(op.f('ix_promotion_events_experiment_id'), table_name='promotion_events')
    op.drop_index(op.f('ix_promotion_events_decision'), table_name='promotion_events')
    op.drop_index(op.f('ix_promotion_events_created_at'), table_name='promotion_events')
    op.drop_table('promotion_events')

    op.drop_index(op.f('ix_shadow_runs_significant_divergence'), table_name='shadow_runs')
    op.drop_index(op.f('ix_shadow_runs_request_id'), table_name='shadow_runs')
    op.drop_index(op.f('ix_shadow_runs_experiment_id'), table_name='shadow_runs')
    op.drop_index(op.f('ix_shadow_runs_created_at'), table_name='shadow_runs')
    op.drop_table('shadow_runs')

    op.drop_index(op.f('ix_experiments_status'), table_name='experiments')
    op.drop_table('experiments')
