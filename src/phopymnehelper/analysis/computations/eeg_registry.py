from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, Literal, Mapping, Optional, Sequence, Tuple, TypeAlias  # noqa: F401 — Literal/TypeAlias retained for nearby comments

import phopymnehelper.type_aliases as types
from phopymnehelper.EEG_data import EEGComputations
from phopymnehelper.analysis.computations.cache import DiskComputationCache
from phopymnehelper.analysis.computations.engine import GraphExecutor
from phopymnehelper.analysis.computations.protocol import DEFAULT_REGISTRY, ArtifactKind, ComputationNode, ComputationRegistry, RunContext, SessionFingerprint
from phopymnehelper.analysis.computations.specific.ADHD_sleep_intrusions import ThetaDeltaSleepIntrusionComputation
from phopymnehelper.analysis.computations.specific.amph_peri_event_spectrogram import AmphPeriEventSpectrogramComputation
from phopymnehelper.analysis.computations.specific.bad_epochs import BadEpochsQCComputation
from phopymnehelper.analysis.computations.specific.EEG_Spectograms import EEGSpectrogramComputation
from phopymnehelper.analysis.computations.specific.eeg_manifold_computation import EEGManifoldComputation
from phopymnehelper.analysis.computations.specific.cognitive_spectral_computation import CognitiveSpectralComputation
from phopymnehelper.analysis.computations.specific.frontal_midline_theta import FrontalMidlineThetaComputation
from phopymnehelper.analysis.computations.specific.eeg_heart_rate import EegHeartRateComputation
from phopymnehelper.analysis.computations.specific.jaw_clench_probability import JawClenchProbabilityComputation
from phopymnehelper.analysis.computations.specific.mental_states import FrameMentalStatesComputation

# xdf_file_name: TypeAlias = str # a name of the xdf file corresponding to a given session
# EEGComputationId: TypeAlias = Literal["time_independent_bad_channels", "bad_epochs", "raw_data_topo", "cwt", "spectogram"]

EEG_COMPUTATION_IDS_ORDERED: Tuple[types.EEGComputationId, ...] = ("time_independent_bad_channels", "bad_epochs", "raw_data_topo", "cwt", "spectogram", "amph_peri_event_spectrogram", "eeg_manifold", "cognitive_spectral")


_EEG_NODES_REGISTERED = False


"""Registered EEG computation nodes wrapping EEGComputations (DAG + shared params)."""

class EEGComputationRegistryHelper:

    @classmethod
    def _register_node_if_absent(cls, registry: ComputationRegistry, node: ComputationNode) -> None:
        if not registry.has(node.id):
            registry.register(node)


    @classmethod
    def _bad_ch_run(cls, ctx: RunContext, params: Mapping[str, Any], dep_outputs: Mapping[str, Any]) -> Any:
        return EEGComputations.time_independent_bad_channels(ctx.raw, **dict(params))


    @classmethod
    def _topo_run(cls, ctx: RunContext, params: Mapping[str, Any], dep_outputs: Mapping[str, Any]) -> Any:
        return EEGComputations.raw_data_topo(ctx.raw, **dict(params))


    @classmethod
    def _cwt_run(cls, ctx: RunContext, params: Mapping[str, Any], dep_outputs: Mapping[str, Any]) -> Any:
        return EEGComputations.raw_morlet_cwt(ctx.raw, **dict(params))


    @classmethod
    def ensure_default_eeg_registry(cls) -> ComputationRegistry:
        global _EEG_NODES_REGISTERED
        if _EEG_NODES_REGISTERED:
            return DEFAULT_REGISTRY
        # Idempotent: DEFAULT_REGISTRY may already hold nodes (e.g. register_eeg_computation_nodes elsewhere or a partial prior run).
        cls.register_eeg_computation_nodes(DEFAULT_REGISTRY)
        _EEG_NODES_REGISTERED = True
        return DEFAULT_REGISTRY


    @classmethod
    def register_eeg_computation_nodes(cls, registry: ComputationRegistry) -> None:
        """Register the standard EEG nodes on a custom registry (for tests or isolated graphs)."""
        cls._register_node_if_absent(registry, ComputationNode(id="time_independent_bad_channels", version="1", deps=(), kind=ArtifactKind.summary, run=cls._bad_ch_run))
        cls._register_node_if_absent(registry, ComputationNode(id="raw_data_topo", version="1", deps=("time_independent_bad_channels",), kind=ArtifactKind.stream, run=cls._topo_run))
        cls._register_node_if_absent(registry, ComputationNode(id="cwt", version="1", deps=("time_independent_bad_channels",), kind=ArtifactKind.stream, run=cls._cwt_run))
        cls._register_node_if_absent(registry, EEGSpectrogramComputation().to_computation_node())
        cls._register_node_if_absent(registry, BadEpochsQCComputation().to_computation_node())
        cls._register_node_if_absent(registry, ThetaDeltaSleepIntrusionComputation().to_computation_node())
        cls._register_node_if_absent(registry, FrontalMidlineThetaComputation().to_computation_node())
        cls._register_node_if_absent(registry, JawClenchProbabilityComputation().to_computation_node())
        cls._register_node_if_absent(registry, EegHeartRateComputation().to_computation_node())
        cls._register_node_if_absent(registry, FrameMentalStatesComputation().to_computation_node())
        cls._register_node_if_absent(registry, AmphPeriEventSpectrogramComputation().to_computation_node())
        cls._register_node_if_absent(registry, EEGManifoldComputation().to_computation_node())
        cls._register_node_if_absent(registry, CognitiveSpectralComputation().to_computation_node())


    @classmethod
    def session_fingerprint_for_raw_or_path(cls, raw: Any, path: Optional[Path] = None, mtime: Optional[float] = None) -> SessionFingerprint:
        if path is not None:
            p = Path(path)
            mt = mtime if mtime is not None else (p.stat().st_mtime if p.exists() else None)
            return SessionFingerprint.from_path(p, mtime=mt)
        desc = getattr(raw, "filenames", None)
        if desc and len(desc) > 0:
            try:
                return SessionFingerprint.from_path(Path(desc[0]), mtime=None)
            except Exception:
                pass
        info_d = getattr(raw, "info", None)
        if info_d is not None:
            d = info_d.get("description", "") or "unknown_raw"
            return SessionFingerprint(canonical_path=str(d), mtime=mtime, extra=())
        return SessionFingerprint(canonical_path="unknown_session", mtime=mtime, extra=())


    @classmethod
    def run_eeg_computations_graph(cls, raw: Any, session: SessionFingerprint, global_params: Optional[Mapping[str, Any]] = None, goals: Optional[Sequence[types.EEGComputationId]] = None, registry: Optional[ComputationRegistry] = None, cache: Optional[DiskComputationCache] = None, use_cache: bool = True, parallel: bool = False, max_workers: int = 4, extras: Optional[Mapping[str, Any]] = None, params_by_node: Optional[Mapping[str, Mapping[str, Any]]] = None) -> Dict[str, Any]:
        out, _meta = cls.run_eeg_computations_graph_with_provenance(raw=raw, session=session, global_params=global_params, goals=goals, registry=registry, cache=cache, use_cache=use_cache, parallel=parallel, max_workers=max_workers, extras=extras, params_by_node=params_by_node)
        return out


    @classmethod
    def run_eeg_computations_graph_with_provenance(cls, raw: Any, session: SessionFingerprint, global_params: Optional[Mapping[str, Any]] = None, goals: Optional[Sequence[types.EEGComputationId]] = None, registry: Optional[ComputationRegistry] = None, cache: Optional[DiskComputationCache] = None, use_cache: bool = True, parallel: bool = False, max_workers: int = 4, extras: Optional[Mapping[str, Any]] = None, params_by_node: Optional[Mapping[str, Mapping[str, Any]]] = None) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
        """Run the EEG graph and return ``(outputs_by_goal, provenance_by_node)``."""
        reg = registry
        if reg is None:
            reg = cls.ensure_default_eeg_registry()
        else:
            if not reg.has("spectogram") or not reg.has("bad_epochs") or not reg.has("theta_delta_sleep_intrusion") or (not reg.has("frontal_midline_theta")) or (not reg.has("jaw_clench_probability")) or (not reg.has("eeg_heart_rate")) or (not reg.has("mental_states")) or (not reg.has("amph_peri_event_spectrogram")) or (not reg.has("eeg_manifold")) or (not reg.has("cognitive_spectral")):
                cls.register_eeg_computation_nodes(reg)
        g = tuple(goals) if goals is not None else EEG_COMPUTATION_IDS_ORDERED
        ctx = RunContext(session=session, raw=raw, extras=dict(extras or {}))
        ex = GraphExecutor(reg, cache)
        return ex.run_with_provenance(ctx, g, global_params=global_params, params_by_node=params_by_node, use_cache=use_cache and cache is not None, parallel=parallel, max_workers=max_workers)


    @classmethod
    def run_eeg_graph_legacy_ordered(cls, **kwargs: Any) -> Dict[str, Any]:
        """Run graph and return a dict with keys in the same order as EEGComputations.all_fcns_dict()."""
        out = cls.run_eeg_computations_graph(**kwargs)
        return {k: out[k] for k in EEG_COMPUTATION_IDS_ORDERED if k in out}

