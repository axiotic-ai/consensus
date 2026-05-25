import unittest
from pathlib import Path
import tempfile
import shutil
from datetime import datetime
from unittest.mock import MagicMock

from consensus.diffusion.protocols import RetrievalResult
from consensus.diffusion.fitness import FitnessScore, GraphFitnessEvaluation
from consensus.diffusion.state import DenoiseStep, DiffusionState
from consensus.io.checkpoints import CheckpointManager
from consensus.summarise.pipeline import PipelineContext
from consensus.domain.models import ArgumentationGraph, GraphNode, GraphEdge

class TestCheckpointing(unittest.TestCase):
    def setUp(self):
        self.test_dir = Path(tempfile.mkdtemp())
        self.context = PipelineContext(
            study_id="test_study",
            round_id="round_1",
            question_id="q1",
            question_text="What is AI?",
            code_version="abc",
            force_restart=False
        )

    def tearDown(self):
        shutil.rmtree(self.test_dir)

    def test_retrieval_result_serialization(self):
        result = RetrievalResult(
            content="Some content",
            source_id="resp_1",
            source_type="response",
            relevance_score=0.9
        )
        data = result.to_dict()
        restored = RetrievalResult.from_dict(data)
        self.assertEqual(restored.content, result.content)
        self.assertEqual(restored.source_id, result.source_id)
        self.assertEqual(restored.source_type, result.source_type)
        self.assertEqual(restored.relevance_score, result.relevance_score)

    def test_fitness_serialization(self):
        score = FitnessScore(
            dimension="groundedness",
            score=4,
            rationale="Good",
            suggestions=("Better quotes",)
        )
        data = score.to_dict()
        restored = FitnessScore.from_dict(data)
        self.assertEqual(restored.dimension, score.dimension)
        self.assertEqual(restored.score, score.score)
        self.assertEqual(restored.rationale, score.rationale)
        self.assertEqual(restored.suggestions, score.suggestions)

        eval = GraphFitnessEvaluation(
            groundedness=score,
            coverage=score,
            atomicity=score,
            non_redundancy=score,
            relation_coherence=score,
            dissent_preservation=score
        )
        eval_data = eval.to_dict()
        restored_eval = GraphFitnessEvaluation.from_dict(eval_data)
        self.assertEqual(restored_eval.groundedness.score, 4)
        self.assertEqual(restored_eval.to_dict()["type"], "graph")

    def test_diffusion_state_serialization(self):
        # Create a dummy graph for the draft
        graph = ArgumentationGraph(
            schema_version="1.0",
            study_id="s",
            round_id="r",
            question_id="q",
            generated_at=datetime.now(),
            model="m",
            prompt_version="p",
            code_version="c",
            nodes=(),
            edges=()
        )
        
        state = DiffusionState(
            trajectory_id="traj_1",
            current_draft=graph,
            initial_draft=graph,
            total_steps=2
        )
        
        result = RetrievalResult("c", "s", "t")
        state.record_step(
            refined_draft=graph,
            gaps=["gap1"],
            queries=["query1"],
            retrieved=[result],
            changes_summary="changes"
        )
        
        data = state.to_dict()
        restored = DiffusionState.from_dict(data, "graph")
        
        self.assertEqual(restored.trajectory_id, state.trajectory_id)
        self.assertEqual(len(restored.steps), 1)
        self.assertEqual(restored.steps[0].gaps_identified, ["gap1"])
        self.assertEqual(restored.steps[0].retrieved_items[0].content, "c")

    def test_narrative_serialization(self):
        """Test that narrative (str) drafts can be serialized and deserialized."""
        from consensus.diffusion.state_io import serialize_artefact, deserialize_artefact

        narrative = "This is a test narrative summary of the expert consultation."

        # Serialize
        data = serialize_artefact(narrative)
        self.assertEqual(data["type"], "narrative")
        self.assertEqual(data["text"], narrative)

        # Deserialize
        restored = deserialize_artefact(data, "narrative")
        self.assertEqual(restored, narrative)

    def test_narrative_state_serialization(self):
        """Test that DiffusionState with narrative drafts serializes correctly."""
        narrative = "Initial narrative draft."

        state = DiffusionState(
            trajectory_id="traj_narr_1",
            current_draft=narrative,
            initial_draft=narrative,
            total_steps=2
        )

        result = RetrievalResult("content", "src", "type")
        state.record_step(
            refined_draft="Refined narrative draft.",
            gaps=["gap1"],
            queries=["query1"],
            retrieved=[result],
            changes_summary="refined"
        )

        data = state.to_dict()
        restored = DiffusionState.from_dict(data, "narrative")

        self.assertEqual(restored.trajectory_id, "traj_narr_1")
        self.assertEqual(restored.initial_draft, narrative)
        self.assertEqual(restored.current_draft, "Refined narrative draft.")
        self.assertEqual(len(restored.steps), 1)

    def test_checkpoint_manager_drafts(self):
        manager = CheckpointManager(self.test_dir, self.context)
        
        graph = ArgumentationGraph(
            schema_version="1.0",
            study_id="s",
            round_id="r",
            question_id="q",
            generated_at=datetime.now(),
            model="m",
            prompt_version="p",
            code_version="c",
            nodes=(),
            edges=()
        )
        drafts = [graph, graph]
        
        manager.save_initial_drafts("graph_extraction", drafts)
        loaded = manager.load_initial_drafts("graph_extraction", "graph")
        
        self.assertIsNotNone(loaded)
        self.assertEqual(len(loaded), 2)
        self.assertEqual(loaded[0].study_id, "s")

    def test_checkpoint_manager_trajectory(self):
        manager = CheckpointManager(self.test_dir, self.context)
        graph = ArgumentationGraph(
            schema_version="1.0",
            study_id="s",
            round_id="r",
            question_id="q",
            generated_at=datetime.now(),
            model="m",
            prompt_version="p",
            code_version="c",
            nodes=(),
            edges=()
        )
        state = DiffusionState(
            trajectory_id="traj_01",
            current_draft=graph,
            initial_draft=graph,
            total_steps=2
        )
        
        manager.save_trajectory("graph_extraction", state)
        loaded = manager.load_trajectory("graph_extraction", "traj_01", "graph")
        
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.trajectory_id, "traj_01")

    def test_force_restart(self):
        # Create a checkpoint
        manager = CheckpointManager(self.test_dir, self.context)
        manager._get_stage_dir("test_stage")
        checkpoint_path = self.test_dir / "test_study" / "round_1" / "q1"
        self.assertTrue((checkpoint_path / "test_stage").exists())
        
        # New context with force_restart
        new_context = PipelineContext(
            study_id="test_study",
            round_id="round_1",
            question_id="q1",
            question_text="What is AI?",
            code_version="abc",
            force_restart=True
        )
        # Pass force_restart from context
        CheckpointManager(self.test_dir, new_context, force_restart=new_context.force_restart)
        
        # Checkpoint dir should be gone
        self.assertFalse(checkpoint_path.exists())

if __name__ == "__main__":
    unittest.main()

