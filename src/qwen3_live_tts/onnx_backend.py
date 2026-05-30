from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Literal

import numpy as np
from scipy.signal import resample_poly

ONNXProviderPreference = Literal["auto", "directml", "openvino", "cpu"]

REQUIRED_ELBRUNO_FILES = (
    "talker_prefill.onnx",
    "talker_decode.onnx",
    "code_predictor.onnx",
    "vocoder.onnx",
    "embeddings/config.json",
    "embeddings/text_embedding.npy",
    "embeddings/talker_codec_embedding.npy",
    "embeddings/speaker_ids.json",
    "tokenizer/vocab.json",
    "tokenizer/merges.txt",
)

QWEN_ADDED_TOKENS = [
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|object_ref_start|>",
    "<|object_ref_end|>",
    "<|box_start|>",
    "<|box_end|>",
    "<|quad_start|>",
    "<|quad_end|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|vision_pad|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<tool_call>",
    "</tool_call>",
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
    "<|fim_pad|>",
    "<|repo_name|>",
    "<|file_sep|>",
    "<tool_response>",
    "</tool_response>",
    "<think>",
    "</think>",
    "<|audio_start|>",
    "<|audio_end|>",
    "<tts_pad>",
    "<tts_text_bos>",
    "<tts_text_eod>",
    "<tts_text_bos_single>",
    "<|audio_pad|>",
]


@dataclass(frozen=True)
class ONNXRuntimeInfo:
    package_available: bool
    available_providers: tuple[str, ...]
    selected_providers: tuple[str, ...]
    preference: ONNXProviderPreference


class ONNXBackendUnavailable(RuntimeError):
    pass


def available_onnx_providers() -> tuple[str, ...]:
    try:
        import onnxruntime as ort
    except ImportError:
        return ()
    return tuple(ort.get_available_providers())


def select_onnx_providers(
    preference: ONNXProviderPreference = "auto",
    available: tuple[str, ...] | None = None,
) -> tuple[str, ...]:
    available = available if available is not None else available_onnx_providers()
    selected: list[str] = []

    def add(name: str) -> None:
        if name in available and name not in selected:
            selected.append(name)

    if preference == "directml":
        add("DmlExecutionProvider")
    elif preference == "openvino":
        add("OpenVINOExecutionProvider")
    elif preference == "cpu":
        add("CPUExecutionProvider")
    elif preference == "auto":
        add("DmlExecutionProvider")
        add("OpenVINOExecutionProvider")
    else:
        raise ValueError(f"Unknown ONNX provider preference: {preference}")

    add("CPUExecutionProvider")
    return tuple(selected)


def inspect_onnx_runtime(preference: ONNXProviderPreference = "auto") -> ONNXRuntimeInfo:
    available = available_onnx_providers()
    return ONNXRuntimeInfo(
        package_available=bool(available),
        available_providers=available,
        selected_providers=select_onnx_providers(preference, available),
        preference=preference,
    )


def validate_elbruno_model_dir(model_dir: Path) -> list[str]:
    missing: list[str] = []
    for rel in REQUIRED_ELBRUNO_FILES:
        if not (model_dir / rel).exists():
            missing.append(rel)
    return missing


def onnx_install_hint(preference: ONNXProviderPreference) -> str:
    if preference == "directml":
        return "uv sync --extra onnx-directml"
    if preference == "openvino":
        return "uv sync --extra onnx-openvino"
    return "uv sync --extra onnx-cpu"


def normalize_language(language: str) -> str:
    value = language.strip().lower().replace("-", "_")
    aliases = {"en": "english", "zh": "chinese", "ja": "japanese", "ko": "korean", "es": "spanish"}
    return aliases.get(value, value or "auto")


def _softmax(logits: np.ndarray) -> np.ndarray:
    logits = logits.astype(np.float64, copy=False)
    logits = logits - np.nanmax(logits)
    exp = np.exp(logits)
    total = exp.sum()
    if not np.isfinite(total) or total <= 0:
        out = np.zeros_like(exp, dtype=np.float64)
        out[int(np.nanargmax(logits))] = 1.0
        return out
    return exp / total


def sample_token(
    logits: np.ndarray,
    *,
    rng: np.random.Generator,
    temperature: float,
    top_k: int,
    top_p: float,
) -> int:
    scores = np.asarray(logits, dtype=np.float64).copy()
    if temperature and temperature > 0:
        scores /= float(temperature)
    if top_k and 0 < top_k < scores.shape[0]:
        threshold = np.partition(scores, -top_k)[-top_k]
        scores[scores < threshold] = -np.inf
    if top_p and 0 < top_p < 1.0:
        order = np.argsort(scores)[::-1]
        sorted_scores = scores[order]
        probs = _softmax(sorted_scores)
        cumulative = np.cumsum(probs)
        remove = cumulative > top_p
        if remove.any():
            remove[0] = False
            scores[order[remove]] = -np.inf
    probs = _softmax(scores)
    return int(rng.choice(probs.shape[0], p=probs))


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


class QwenOnnxTokenizer:
    def __init__(self, tokenizer_dir: Path) -> None:
        try:
            from tokenizers import AddedToken, Tokenizer
            from tokenizers.decoders import ByteLevel as ByteLevelDecoder
            from tokenizers.models import BPE
            from tokenizers.pre_tokenizers import ByteLevel
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ONNXBackendUnavailable(
                "tokenizers is required for the ONNX backend. Install with one of the ONNX extras, "
                "for example: uv sync --extra onnx-directml"
            ) from exc

        model = BPE.from_file(str(tokenizer_dir / "vocab.json"), str(tokenizer_dir / "merges.txt"), fuse_unk=False)
        tokenizer = Tokenizer(model)
        tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False, use_regex=True)
        tokenizer.decoder = ByteLevelDecoder()
        tokenizer.add_special_tokens([AddedToken(token, special=True, normalized=False) for token in QWEN_ADDED_TOKENS])
        self._tokenizer = tokenizer

    def encode(self, text: str) -> np.ndarray:
        return np.asarray(self._tokenizer.encode(text).ids, dtype=np.int64)

    def build_assistant_prompt(self, text: str) -> np.ndarray:
        return self.encode(f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n")

    def build_instruct_prompt(self, instruct: str | None) -> np.ndarray | None:
        if not instruct:
            return None
        return self.encode(f"<|im_start|>user\n{instruct}<|im_end|>\n")

    def build_reference_prompt(self, text: str) -> np.ndarray:
        return self.encode(f"<|im_start|>assistant\n{text}<|im_end|>\n")


class QwenOnnxEmbeddings:
    def __init__(self, embeddings_dir: Path) -> None:
        self.embeddings_dir = embeddings_dir
        self.config = json.loads((embeddings_dir / "config.json").read_text(encoding="utf-8"))
        self.talker_config = self.config["talker"]
        self.code_predictor_config = self.config["code_predictor"]
        self.tts_config = self.config["tts"]
        self.language_ids = {str(k).lower(): int(v) for k, v in self.config.get("language_ids", {}).items()}
        self.speaker_dialect = {str(k).lower(): v for k, v in self.config.get("speaker_dialect", {}).items()}

        self.text_embedding = np.load(embeddings_dir / "text_embedding.npy", mmap_mode="r")
        self.fc1_weight = np.load(embeddings_dir / "text_projection_fc1_weight.npy", mmap_mode="r")
        self.fc1_bias = np.load(embeddings_dir / "text_projection_fc1_bias.npy", mmap_mode="r")
        self.fc2_weight = np.load(embeddings_dir / "text_projection_fc2_weight.npy", mmap_mode="r")
        self.fc2_bias = np.load(embeddings_dir / "text_projection_fc2_bias.npy", mmap_mode="r")
        self.talker_codec_embedding = np.load(embeddings_dir / "talker_codec_embedding.npy", mmap_mode="r")
        self.cp_codec_embeddings = [
            np.load(embeddings_dir / f"cp_codec_embedding_{idx}.npy", mmap_mode="r") for idx in range(15)
        ]
        self.speaker_ids = json.loads((embeddings_dir / "speaker_ids.json").read_text(encoding="utf-8"))
        self.speaker_ids = {str(k).lower(): int(v) for k, v in self.speaker_ids.items()}

        weight_path = embeddings_dir / "cp_projection_weight.npy"
        bias_path = embeddings_dir / "cp_projection_bias.npy"
        self.cp_projection_weight = np.load(weight_path, mmap_mode="r") if weight_path.exists() else None
        self.cp_projection_bias = np.load(bias_path, mmap_mode="r") if bias_path.exists() else None
        self._projected_talker_codec: np.ndarray | None = None
        self._projected_cp_codec: list[np.ndarray] | None = None

    @property
    def hidden_size(self) -> int:
        return int(self.talker_config["hidden_size"])

    @property
    def cp_hidden_size(self) -> int:
        return int(self.cp_codec_embeddings[0].shape[1])

    @property
    def cp_model_hidden_size(self) -> int:
        return int(self.code_predictor_config.get("hidden_size") or self.cp_hidden_size)

    @property
    def has_cp_projection(self) -> bool:
        return self.cp_projection_weight is not None and self.cp_projection_bias is not None

    def text_project_ids(self, token_ids: Iterable[int] | np.ndarray) -> np.ndarray:
        ids = np.asarray(list(token_ids) if not isinstance(token_ids, np.ndarray) else token_ids, dtype=np.int64)
        text = np.asarray(self.text_embedding[ids], dtype=np.float32)
        hidden = _silu(
            text @ np.asarray(self.fc1_weight, dtype=np.float32).T + np.asarray(self.fc1_bias, dtype=np.float32)
        )
        projected = hidden @ np.asarray(self.fc2_weight, dtype=np.float32).T + np.asarray(
            self.fc2_bias, dtype=np.float32
        )
        return np.asarray(projected, dtype=np.float32)

    def text_project_token(self, token_id: int) -> np.ndarray:
        return self.text_project_ids(np.asarray([token_id], dtype=np.int64))[0]

    def talker_codec_embed(self, token_id: int) -> np.ndarray:
        return np.asarray(self.talker_codec_embedding[int(token_id)], dtype=np.float32)

    def cp_codec_embed(self, group_index: int, token_id: int) -> np.ndarray:
        return np.asarray(self.cp_codec_embeddings[group_index][int(token_id)], dtype=np.float32)

    def speaker_id(self, speaker: str | None) -> int:
        name = (speaker or "ryan").lower()
        if name not in self.speaker_ids:
            choices = ", ".join(sorted(self.speaker_ids))
            raise ValueError(f"Unknown ONNX speaker {speaker!r}. Available speakers: {choices}")
        return self.speaker_ids[name]

    def language_id(self, language: str, speaker: str | None = None) -> int | None:
        lang = normalize_language(language)
        if lang == "auto":
            return None
        if speaker:
            dialect = self.speaker_dialect.get(speaker.lower())
            if dialect:
                lang = str(dialect).lower()
        if lang not in self.language_ids:
            choices = ", ".join(sorted(["auto", *self.language_ids.keys()]))
            raise ValueError(f"Unsupported ONNX language {language!r}. Available languages: {choices}")
        return self.language_ids[lang]

    def cp_project(self, vector: np.ndarray) -> np.ndarray:
        if not self.has_cp_projection:
            raise RuntimeError("CP projection weights are not available")
        assert self.cp_projection_weight is not None
        assert self.cp_projection_bias is not None
        weight = np.asarray(self.cp_projection_weight, dtype=np.float32)
        bias = np.asarray(self.cp_projection_bias, dtype=np.float32)
        input_vector = np.zeros((weight.shape[1],), dtype=np.float32)
        take = min(input_vector.shape[0], vector.shape[0])
        input_vector[:take] = vector[:take]
        return np.asarray(weight @ input_vector + bias, dtype=np.float32)

    def projected_talker_codec_embed(self, token_id: int) -> np.ndarray:
        if not self.has_cp_projection:
            return self.talker_codec_embed(token_id)
        if self._projected_talker_codec is None:
            weight = np.asarray(self.cp_projection_weight, dtype=np.float32)
            bias = np.asarray(self.cp_projection_bias, dtype=np.float32)
            table = np.asarray(self.talker_codec_embedding, dtype=np.float32)
            self._projected_talker_codec = np.asarray(table @ weight.T + bias, dtype=np.float32)
        return self._projected_talker_codec[int(token_id)]

    def projected_cp_codec_embed(self, group_index: int, token_id: int) -> np.ndarray:
        if not self.has_cp_projection:
            return self.cp_codec_embed(group_index, token_id)
        if self._projected_cp_codec is None:
            weight = np.asarray(self.cp_projection_weight, dtype=np.float32)
            bias = np.asarray(self.cp_projection_bias, dtype=np.float32)
            projected: list[np.ndarray] = []
            for table in self.cp_codec_embeddings:
                base = np.zeros((table.shape[0], weight.shape[1]), dtype=np.float32)
                raw = np.asarray(table, dtype=np.float32)
                base[:, : raw.shape[1]] = raw
                projected.append(np.asarray(base @ weight.T + bias, dtype=np.float32))
            self._projected_cp_codec = projected
        return self._projected_cp_codec[group_index][int(token_id)]


class OrtSession:
    def __init__(self, path: Path, providers: tuple[str, ...], *, directml_safe: bool = False) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if directml_safe:
            options.enable_mem_pattern = False
            try:
                options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            except AttributeError:
                pass
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=list(providers))
        self.input_names = tuple(item.name for item in self.session.get_inputs())
        self.output_names = tuple(item.name for item in self.session.get_outputs())

    def run(self, feed: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        outputs = self.session.run(None, feed)
        return dict(zip(self.output_names, outputs))

    def run_list(self, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        return self.session.run(None, feed)


def make_session_providers(info: ONNXRuntimeInfo, *, vocoder: bool = False) -> tuple[str, ...]:
    if vocoder and info.preference == "directml" and "CPUExecutionProvider" in info.available_providers:
        return ("CPUExecutionProvider",)
    return info.selected_providers


class QwenOnnxLanguageModel:
    def __init__(self, model_dir: Path, embeddings: QwenOnnxEmbeddings, runtime: ONNXRuntimeInfo) -> None:
        self.model_dir = model_dir
        self.embeddings = embeddings
        self.runtime = runtime
        self.providers = make_session_providers(runtime)
        self.directml_safe = "DmlExecutionProvider" in self.providers
        self.prefill_session: OrtSession | None = None
        self.decode_session: OrtSession | None = None
        self.cp_session: OrtSession | None = None
        self.rng = np.random.default_rng()

    @property
    def hidden_size(self) -> int:
        return self.embeddings.hidden_size

    @property
    def cp_input_dim(self) -> int:
        return self.embeddings.cp_model_hidden_size if self.embeddings.has_cp_projection else self.hidden_size

    def _prefill(self) -> OrtSession:
        if self.prefill_session is None:
            self.prefill_session = OrtSession(
                self.model_dir / "talker_prefill.onnx", self.providers, directml_safe=self.directml_safe
            )
        return self.prefill_session

    def _decode(self) -> OrtSession:
        if self.decode_session is None:
            self.decode_session = OrtSession(
                self.model_dir / "talker_decode.onnx", self.providers, directml_safe=self.directml_safe
            )
        return self.decode_session

    def _cp(self) -> OrtSession:
        if self.cp_session is None:
            self.cp_session = OrtSession(
                self.model_dir / "code_predictor.onnx", self.providers, directml_safe=self.directml_safe
            )
        return self.cp_session

    def generate(
        self,
        token_ids: np.ndarray,
        *,
        speaker: str | None,
        language: str,
        max_new_tokens: int,
        temperature: float,
        top_k: int,
        top_p: float,
        repetition_penalty: float,
        speaker_embedding: np.ndarray | None = None,
        instruct_ids: np.ndarray | None = None,
        ref_token_ids: np.ndarray | None = None,
        ref_audio_codes: np.ndarray | None = None,
    ) -> np.ndarray:
        speaker_id = -1 if speaker_embedding is not None else self.embeddings.speaker_id(speaker)
        inputs_embeds, trailing_hidden, tts_pad_embed = self._build_prefill_embedding(
            token_ids,
            speaker_id=speaker_id,
            speaker=speaker,
            language=language,
            speaker_embedding=speaker_embedding,
            instruct_ids=instruct_ids,
            ref_token_ids=ref_token_ids,
            ref_audio_codes=ref_audio_codes,
        )
        prefill_len = int(inputs_embeds.shape[1])
        attention_mask = np.ones((1, prefill_len), dtype=np.int64)
        position_ids = np.broadcast_to(np.arange(prefill_len, dtype=np.int64), (3, 1, prefill_len)).copy()

        prefill_outputs = self._prefill().run_list(
            {
                "inputs_embeds": inputs_embeds.astype(np.float32),
                "attention_mask": attention_mask,
                "position_ids": position_ids,
            }
        )
        logits = prefill_outputs[0]
        hidden_states = prefill_outputs[1]
        past_keys, past_values = self._stack_prefill_kv(prefill_outputs[2:], prefill_len)
        self.prefill_session = None

        cfg = self.embeddings.talker_config
        cp_cfg = self.embeddings.code_predictor_config
        vocab_size = int(cfg["vocab_size"])
        eos_id = int(cfg["codec_eos_token_id"])
        cp_vocab_size = int(cp_cfg["vocab_size"])
        generated_codes: list[np.ndarray] = []
        generated_tokens: list[int] = []

        for step in range(max_new_tokens):
            step_logits = np.asarray(logits).reshape(-1, np.asarray(logits).shape[-1])[-1].astype(np.float64)
            step_logits = step_logits[-vocab_size:].copy()
            if step < 2:
                step_logits[eos_id] = -np.inf
            if generated_tokens and repetition_penalty and repetition_penalty != 1.0:
                for token in set(generated_tokens):
                    if 0 <= token < step_logits.shape[0]:
                        step_logits[token] = (
                            step_logits[token] / repetition_penalty
                            if step_logits[token] > 0
                            else step_logits[token] * repetition_penalty
                        )
            for token in range(cp_vocab_size, vocab_size):
                if token != eos_id:
                    step_logits[token] = -np.inf

            group0 = sample_token(step_logits, rng=self.rng, temperature=temperature, top_k=top_k, top_p=top_p)
            if group0 == eos_id:
                break
            generated_tokens.append(group0)

            codes = np.zeros((16,), dtype=np.int64)
            codes[0] = group0
            last_hidden = np.asarray(hidden_states, dtype=np.float32).reshape(-1, self.hidden_size)[-1]
            group0_embed = self.embeddings.talker_codec_embed(group0)

            if self.embeddings.has_cp_projection:
                cp_current = np.stack(
                    [self.embeddings.cp_project(last_hidden), self.embeddings.projected_talker_codec_embed(group0)],
                    axis=0,
                )
            else:
                cp_current = np.stack([last_hidden[: self.cp_input_dim], group0_embed[: self.cp_input_dim]], axis=0)

            cp_past_len = 0
            cp_past_keys = np.empty(
                (
                    int(cp_cfg["num_hidden_layers"]),
                    1,
                    int(cp_cfg["num_key_value_heads"]),
                    0,
                    int(cp_cfg["head_dim"]),
                ),
                dtype=np.float32,
            )
            cp_past_values = cp_past_keys.copy()

            for group_idx in range(1, 16):
                cp_session = self._cp()
                step_name = "generation_steps" if "generation_steps" in cp_session.input_names else "generation_step"
                feed = {
                    "inputs_embeds": cp_current[None, :, :].astype(np.float32),
                    step_name: np.asarray([group_idx - 1], dtype=np.int64),
                    "past_keys": cp_past_keys.astype(np.float32),
                    "past_values": cp_past_values.astype(np.float32),
                }
                cp_outputs = cp_session.run(feed)
                cp_logits = cp_outputs.get("logits")
                if cp_logits is None:
                    cp_logits = next(iter(cp_outputs.values()))
                cp_step_logits = np.asarray(cp_logits).reshape(-1, np.asarray(cp_logits).shape[-1])[-1]
                cp_token = sample_token(
                    cp_step_logits[-cp_vocab_size:],
                    rng=self.rng,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                )
                codes[group_idx] = cp_token
                cp_past_len += cp_current.shape[0]
                cp_past_keys = np.asarray(cp_outputs["present_keys"], dtype=np.float32)
                cp_past_values = np.asarray(cp_outputs["present_values"], dtype=np.float32)
                if group_idx < 15:
                    if self.embeddings.has_cp_projection:
                        cp_next = self.embeddings.projected_cp_codec_embed(group_idx - 1, cp_token)
                    else:
                        cp_next = self.embeddings.cp_codec_embed(group_idx - 1, cp_token)[: self.cp_input_dim]
                    cp_current = cp_next[None, :]

            generated_codes.append(codes.copy())

            next_input = self.embeddings.talker_codec_embed(int(codes[0])).copy()
            for group_idx in range(1, 16):
                cp_embed = self.embeddings.cp_codec_embed(group_idx - 1, int(codes[group_idx]))
                next_input[: self.embeddings.cp_hidden_size] += cp_embed[: self.embeddings.cp_hidden_size]
            if step < trailing_hidden.shape[0]:
                next_input += trailing_hidden[step]
            else:
                next_input += tts_pad_embed

            new_len = prefill_len + step + 1
            decode_feed = {
                "inputs_embeds": next_input.reshape(1, 1, self.hidden_size).astype(np.float32),
                "attention_mask": np.ones((1, new_len), dtype=np.int64),
                "position_ids": np.asarray(
                    [[[prefill_len + step]], [[prefill_len + step]], [[prefill_len + step]]], dtype=np.int64
                ),
                "past_keys": past_keys.astype(np.float32),
                "past_values": past_values.astype(np.float32),
            }
            decode_outputs = self._decode().run(decode_feed)
            logits = decode_outputs["logits"]
            hidden_states = decode_outputs["hidden_states"]
            past_keys = np.asarray(decode_outputs["present_keys"], dtype=np.float32)
            past_values = np.asarray(decode_outputs["present_values"], dtype=np.float32)

        if not generated_codes:
            return np.zeros((1, 16, 0), dtype=np.int64)
        stacked = np.stack(generated_codes, axis=0)
        return np.transpose(stacked, (1, 0))[None, :, :].astype(np.int64)

    def _codes_to_tensor(self, generated_codes: list[np.ndarray]) -> np.ndarray:
        if not generated_codes:
            return np.zeros((1, 16, 0), dtype=np.int64)
        stacked = np.stack(generated_codes, axis=0)
        return np.transpose(stacked, (1, 0))[None, :, :].astype(np.int64)

    def generate_stream(
        self,
        token_ids: np.ndarray,
        *,
        speaker: str | None,
        language: str,
        max_new_tokens: int,
        temperature: float,
        top_k: int,
        top_p: float,
        repetition_penalty: float,
        speaker_embedding: np.ndarray | None = None,
        instruct_ids: np.ndarray | None = None,
        ref_token_ids: np.ndarray | None = None,
        ref_audio_codes: np.ndarray | None = None,
        yield_every_frames: int = 8,
    ) -> Iterator[np.ndarray]:
        yield_every_frames = max(1, int(yield_every_frames))
        speaker_id = -1 if speaker_embedding is not None else self.embeddings.speaker_id(speaker)
        inputs_embeds, trailing_hidden, tts_pad_embed = self._build_prefill_embedding(
            token_ids,
            speaker_id=speaker_id,
            speaker=speaker,
            language=language,
            speaker_embedding=speaker_embedding,
            instruct_ids=instruct_ids,
            ref_token_ids=ref_token_ids,
            ref_audio_codes=ref_audio_codes,
        )
        prefill_len = int(inputs_embeds.shape[1])
        attention_mask = np.ones((1, prefill_len), dtype=np.int64)
        position_ids = np.broadcast_to(np.arange(prefill_len, dtype=np.int64), (3, 1, prefill_len)).copy()

        prefill_outputs = self._prefill().run_list(
            {
                "inputs_embeds": inputs_embeds.astype(np.float32),
                "attention_mask": attention_mask,
                "position_ids": position_ids,
            }
        )
        logits = prefill_outputs[0]
        hidden_states = prefill_outputs[1]
        past_keys, past_values = self._stack_prefill_kv(prefill_outputs[2:], prefill_len)
        self.prefill_session = None

        cfg = self.embeddings.talker_config
        cp_cfg = self.embeddings.code_predictor_config
        vocab_size = int(cfg["vocab_size"])
        eos_id = int(cfg["codec_eos_token_id"])
        cp_vocab_size = int(cp_cfg["vocab_size"])
        pending_codes: list[np.ndarray] = []
        generated_tokens: list[int] = []

        for step in range(max_new_tokens):
            step_logits = np.asarray(logits).reshape(-1, np.asarray(logits).shape[-1])[-1].astype(np.float64)
            step_logits = step_logits[-vocab_size:].copy()
            if step < 2:
                step_logits[eos_id] = -np.inf
            if generated_tokens and repetition_penalty and repetition_penalty != 1.0:
                for token in set(generated_tokens):
                    if 0 <= token < step_logits.shape[0]:
                        step_logits[token] = (
                            step_logits[token] / repetition_penalty
                            if step_logits[token] > 0
                            else step_logits[token] * repetition_penalty
                        )
            for token in range(cp_vocab_size, vocab_size):
                if token != eos_id:
                    step_logits[token] = -np.inf

            group0 = sample_token(step_logits, rng=self.rng, temperature=temperature, top_k=top_k, top_p=top_p)
            if group0 == eos_id:
                break
            generated_tokens.append(group0)

            codes = np.zeros((16,), dtype=np.int64)
            codes[0] = group0
            last_hidden = np.asarray(hidden_states, dtype=np.float32).reshape(-1, self.hidden_size)[-1]
            group0_embed = self.embeddings.talker_codec_embed(group0)

            if self.embeddings.has_cp_projection:
                cp_current = np.stack(
                    [self.embeddings.cp_project(last_hidden), self.embeddings.projected_talker_codec_embed(group0)],
                    axis=0,
                )
            else:
                cp_current = np.stack([last_hidden[: self.cp_input_dim], group0_embed[: self.cp_input_dim]], axis=0)

            cp_past_keys = np.empty(
                (
                    int(cp_cfg["num_hidden_layers"]),
                    1,
                    int(cp_cfg["num_key_value_heads"]),
                    0,
                    int(cp_cfg["head_dim"]),
                ),
                dtype=np.float32,
            )
            cp_past_values = cp_past_keys.copy()

            for group_idx in range(1, 16):
                cp_session = self._cp()
                step_name = "generation_steps" if "generation_steps" in cp_session.input_names else "generation_step"
                feed = {
                    "inputs_embeds": cp_current[None, :, :].astype(np.float32),
                    step_name: np.asarray([group_idx - 1], dtype=np.int64),
                    "past_keys": cp_past_keys.astype(np.float32),
                    "past_values": cp_past_values.astype(np.float32),
                }
                cp_outputs = cp_session.run(feed)
                cp_logits = cp_outputs.get("logits")
                if cp_logits is None:
                    cp_logits = next(iter(cp_outputs.values()))
                cp_step_logits = np.asarray(cp_logits).reshape(-1, np.asarray(cp_logits).shape[-1])[-1]
                cp_token = sample_token(
                    cp_step_logits[-cp_vocab_size:],
                    rng=self.rng,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                )
                codes[group_idx] = cp_token
                cp_past_keys = np.asarray(cp_outputs["present_keys"], dtype=np.float32)
                cp_past_values = np.asarray(cp_outputs["present_values"], dtype=np.float32)
                if group_idx < 15:
                    if self.embeddings.has_cp_projection:
                        cp_next = self.embeddings.projected_cp_codec_embed(group_idx - 1, cp_token)
                    else:
                        cp_next = self.embeddings.cp_codec_embed(group_idx - 1, cp_token)[: self.cp_input_dim]
                    cp_current = cp_next[None, :]

            pending_codes.append(codes.copy())
            if len(pending_codes) >= yield_every_frames:
                yield self._codes_to_tensor(pending_codes)
                pending_codes = []

            next_input = self.embeddings.talker_codec_embed(int(codes[0])).copy()
            for group_idx in range(1, 16):
                cp_embed = self.embeddings.cp_codec_embed(group_idx - 1, int(codes[group_idx]))
                next_input[: self.embeddings.cp_hidden_size] += cp_embed[: self.embeddings.cp_hidden_size]
            if step < trailing_hidden.shape[0]:
                next_input += trailing_hidden[step]
            else:
                next_input += tts_pad_embed

            new_len = prefill_len + step + 1
            decode_feed = {
                "inputs_embeds": next_input.reshape(1, 1, self.hidden_size).astype(np.float32),
                "attention_mask": np.ones((1, new_len), dtype=np.int64),
                "position_ids": np.asarray(
                    [[[prefill_len + step]], [[prefill_len + step]], [[prefill_len + step]]], dtype=np.int64
                ),
                "past_keys": past_keys.astype(np.float32),
                "past_values": past_values.astype(np.float32),
            }
            decode_outputs = self._decode().run(decode_feed)
            logits = decode_outputs["logits"]
            hidden_states = decode_outputs["hidden_states"]
            past_keys = np.asarray(decode_outputs["present_keys"], dtype=np.float32)
            past_values = np.asarray(decode_outputs["present_values"], dtype=np.float32)

        if pending_codes:
            yield self._codes_to_tensor(pending_codes)

    def _build_prefill_embedding(
        self,
        token_ids: np.ndarray,
        *,
        speaker_id: int,
        speaker: str | None,
        language: str,
        speaker_embedding: np.ndarray | None,
        instruct_ids: np.ndarray | None,
        ref_token_ids: np.ndarray | None = None,
        ref_audio_codes: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cfg = self.embeddings.talker_config
        tts_cfg = self.embeddings.tts_config
        hidden = self.hidden_size

        role = self.embeddings.text_project_ids(token_ids[:3])
        language_id = self.embeddings.language_id(language, speaker=speaker)
        if language_id is None:
            codec_prefix = [cfg["codec_nothink_id"], cfg["codec_think_bos_id"], cfg["codec_think_eos_id"]]
        else:
            codec_prefix = [cfg["codec_think_id"], cfg["codec_think_bos_id"], language_id, cfg["codec_think_eos_id"]]

        speaker_position = -1
        if speaker_id >= 0:
            codec_prefix.append(speaker_id)
        elif speaker_embedding is not None:
            speaker_position = len(codec_prefix)
            codec_prefix.append(cfg["codec_pad_id"])
        codec_prefix.extend([cfg["codec_pad_id"], cfg["codec_bos_id"]])

        tts_pad = self.embeddings.text_project_token(int(tts_cfg["tts_pad_token_id"]))
        tts_bos = self.embeddings.text_project_token(int(tts_cfg["tts_bos_token_id"]))
        tts_eos = self.embeddings.text_project_token(int(tts_cfg["tts_eos_token_id"]))

        talker_embeds: list[np.ndarray] = []
        for idx, codec_token in enumerate(codec_prefix[:-2]):
            if idx == speaker_position and speaker_embedding is not None:
                injected = np.zeros((hidden,), dtype=np.float32)
                injected[: min(hidden, speaker_embedding.shape[0])] = speaker_embedding[
                    : min(hidden, speaker_embedding.shape[0])
                ]
                talker_embeds.append(tts_pad + injected)
            else:
                talker_embeds.append(tts_pad + self.embeddings.talker_codec_embed(int(codec_token)))
        talker_embeds.append(tts_bos + self.embeddings.talker_codec_embed(int(codec_prefix[-2])))

        prefix_parts = []
        if instruct_ids is not None and instruct_ids.size:
            prefix_parts.append(self.embeddings.text_project_ids(instruct_ids))
        prefix_parts.extend([role, np.stack(talker_embeds, axis=0)])

        if ref_token_ids is not None and ref_audio_codes is not None:
            icl_embed = self._build_icl_embedding(
                token_ids=token_ids,
                ref_token_ids=ref_token_ids,
                ref_audio_codes=ref_audio_codes,
                tts_pad=tts_pad,
                tts_eos=tts_eos,
            )
            prefix_parts.append(icl_embed)
            all_embeds = np.concatenate(prefix_parts, axis=0)
            return (
                all_embeds[None, :, :].astype(np.float32),
                tts_pad[None, :].astype(np.float32),
                tts_pad.astype(np.float32),
            )

        first_text = self.embeddings.text_project_ids(token_ids[3:4])[0]
        first = first_text + self.embeddings.talker_codec_embed(int(cfg["codec_bos_id"]))
        prefix_parts.append(first[None, :])
        all_embeds = np.concatenate(prefix_parts, axis=0)

        trailing: list[np.ndarray] = []
        if token_ids.shape[0] > 9:
            trailing.extend(list(self.embeddings.text_project_ids(token_ids[4:-5])))
        trailing.append(tts_eos)
        return (
            all_embeds[None, :, :].astype(np.float32),
            np.stack(trailing, axis=0).astype(np.float32),
            tts_pad.astype(np.float32),
        )

    def _build_icl_embedding(
        self,
        *,
        token_ids: np.ndarray,
        ref_token_ids: np.ndarray,
        ref_audio_codes: np.ndarray,
        tts_pad: np.ndarray,
        tts_eos: np.ndarray,
    ) -> np.ndarray:
        cfg = self.embeddings.talker_config
        ref_text_ids = ref_token_ids[3:-2]
        target_text_ids = token_ids[3:-5]
        combined_ids = np.concatenate([ref_text_ids, target_text_ids]).astype(np.int64)
        text_embed = self.embeddings.text_project_ids(combined_ids)
        text_embed = np.concatenate([text_embed, tts_eos[None, :]], axis=0)

        codec_pad = self.embeddings.talker_codec_embed(int(cfg["codec_pad_id"]))
        text_with_codec_pad = text_embed + codec_pad[None, :]

        codes = self._normalize_ref_audio_codes(ref_audio_codes)
        ref_codec_embed = np.zeros((codes.shape[0], self.hidden_size), dtype=np.float32)
        for frame_idx in range(codes.shape[0]):
            ref_codec_embed[frame_idx] = self.embeddings.talker_codec_embed(int(codes[frame_idx, 0]))
            for group_idx in range(1, int(cfg["num_code_groups"])):
                cp_embed = self.embeddings.cp_codec_embed(group_idx - 1, int(codes[frame_idx, group_idx]))
                ref_codec_embed[frame_idx, : self.embeddings.cp_hidden_size] += cp_embed[
                    : self.embeddings.cp_hidden_size
                ]
        codec_bos = self.embeddings.talker_codec_embed(int(cfg["codec_bos_id"]))
        codec_embed = np.concatenate([codec_bos[None, :], ref_codec_embed], axis=0)
        codec_with_text_pad = codec_embed + tts_pad[None, :]
        return np.concatenate([text_with_codec_pad, codec_with_text_pad], axis=0).astype(np.float32)

    def _normalize_ref_audio_codes(self, ref_audio_codes: np.ndarray) -> np.ndarray:
        codes = np.asarray(ref_audio_codes, dtype=np.int64)
        if codes.ndim != 3 or codes.shape[0] != 1:
            raise ValueError(f"Expected reference audio codes with shape (1, T, 16) or (1, 16, T), got {codes.shape}")
        if codes.shape[2] == 16:
            return codes[0]
        if codes.shape[1] == 16:
            return np.transpose(codes[0], (1, 0))
        raise ValueError(f"Expected reference audio codes with 16 codebooks, got {codes.shape}")

    def _stack_prefill_kv(self, kv_outputs: list[np.ndarray], seq_len: int) -> tuple[np.ndarray, np.ndarray]:
        cfg = self.embeddings.talker_config
        layers = int(cfg["num_hidden_layers"])
        heads = int(cfg["num_key_value_heads"])
        head_dim = int(cfg["head_dim"])
        keys = np.empty((layers, 1, heads, seq_len, head_dim), dtype=np.float32)
        values = np.empty_like(keys)
        for layer in range(layers):
            keys[layer] = np.asarray(kv_outputs[layer * 2], dtype=np.float32).reshape(1, heads, seq_len, head_dim)
            values[layer] = np.asarray(kv_outputs[layer * 2 + 1], dtype=np.float32).reshape(1, heads, seq_len, head_dim)
        return keys, values


class QwenOnnxVocoder:
    sample_rate = 24000
    samples_per_frame = 1920

    def __init__(self, model_dir: Path, runtime: ONNXRuntimeInfo) -> None:
        providers = make_session_providers(runtime, vocoder=True)
        self.session = OrtSession(
            model_dir / "vocoder.onnx", providers, directml_safe="DmlExecutionProvider" in providers
        )
        self.input_name = self.session.input_names[0] if self.session.input_names else "codes"

    def decode(self, codes: np.ndarray) -> np.ndarray:
        if codes.size == 0:
            return np.zeros(0, dtype=np.float32)
        outputs = self.session.run({self.input_name: codes.astype(np.int64)})
        audio = next(iter(outputs.values()))
        return np.asarray(audio, dtype=np.float32).reshape(-1)

    def stream_decode(
        self,
        code_chunks: Iterable[np.ndarray],
        *,
        emit_frames: int = 8,
        left_context_frames: int = 12,
        right_context_frames: int = 6,
    ) -> Iterator[np.ndarray]:
        emit_frames = max(1, int(emit_frames))
        left_context_frames = max(0, int(left_context_frames))
        right_context_frames = max(0, int(right_context_frames))
        pending = np.zeros((16, 0), dtype=np.int64)
        left_context = np.zeros((16, 0), dtype=np.int64)

        def append_codes(current: np.ndarray, new_codes: np.ndarray) -> np.ndarray:
            arr = np.asarray(new_codes, dtype=np.int64)
            if arr.ndim != 3 or arr.shape[0] != 1 or arr.shape[1] != 16:
                raise ValueError(f"Expected ONNX codec chunk shape (1, 16, T), got {arr.shape}")
            if arr.shape[2] == 0:
                return current
            return np.concatenate([current, arr[0]], axis=1)

        def decode_center(center_frames: int, right_frames: int) -> np.ndarray:
            nonlocal pending, left_context
            center = pending[:, :center_frames]
            right = pending[:, center_frames : center_frames + right_frames]
            window = np.concatenate([left_context, center, right], axis=1)
            audio = self.decode(window[None, :, :])
            start = left_context.shape[1] * self.samples_per_frame
            end = start + center_frames * self.samples_per_frame
            emitted = np.asarray(audio[start:end], dtype=np.float32)
            if left_context_frames:
                left_context = np.concatenate([left_context, center], axis=1)[:, -left_context_frames:]
            else:
                left_context = np.zeros((16, 0), dtype=np.int64)
            pending = pending[:, center_frames:]
            return emitted

        for chunk in code_chunks:
            pending = append_codes(pending, chunk)
            while pending.shape[1] >= emit_frames + right_context_frames:
                audio = decode_center(emit_frames, right_context_frames)
                if audio.size:
                    yield audio

        while pending.shape[1] > 0:
            center_frames = min(emit_frames, pending.shape[1])
            audio = decode_center(center_frames, 0)
            if audio.size:
                yield audio


class QwenOnnxSpeechTokenizer:
    sample_rate = 24000

    def __init__(self, model_dir: Path, runtime: ONNXRuntimeInfo) -> None:
        model_path = self._find_model_path(model_dir)
        providers = make_session_providers(runtime)
        self.session = OrtSession(model_path, providers, directml_safe="DmlExecutionProvider" in providers)

    def _find_model_path(self, model_dir: Path) -> Path:
        for local in (
            model_dir / "tokenizer12hz_encode.onnx",
            model_dir / "onnx_kv_06b" / "tokenizer12hz_encode.onnx",
            model_dir / "onnx_kv" / "tokenizer12hz_encode.onnx",
        ):
            if local.exists():
                return local
        try:
            from huggingface_hub import snapshot_download

            path = snapshot_download(
                "zukky/Qwen3-TTS-ONNX-DLL",
                allow_patterns=["onnx_kv_06b/tokenizer12hz_encode.onnx"],
            )
        except Exception as exc:
            raise FileNotFoundError(
                "Transcript-conditioned ONNX voice cloning needs tokenizer12hz_encode.onnx. "
                "Add it to the ONNX model directory or allow download from zukky/Qwen3-TTS-ONNX-DLL."
            ) from exc
        resolved = Path(path) / "onnx_kv_06b" / "tokenizer12hz_encode.onnx"
        if not resolved.exists():
            raise FileNotFoundError(f"Downloaded speech tokenizer was not found: {resolved}")
        return resolved

    def encode_wav(self, path: Path) -> np.ndarray:
        import soundfile as sf

        wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
        audio = np.asarray(wav, dtype=np.float32)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if int(sr) != self.sample_rate:
            gcd = int(np.gcd(int(sr), self.sample_rate))
            audio = resample_poly(audio, self.sample_rate // gcd, int(sr) // gcd).astype(np.float32)
        if audio.size == 0:
            raise ValueError(f"Reference audio is empty: {path}")

        input_names = set(self.session.input_names)
        if {"input_values", "padding_mask"}.issubset(input_names):
            feed = {
                "input_values": audio[None, :].astype(np.float32),
                "padding_mask": np.ones((1, audio.shape[0]), dtype=np.int64),
            }
        else:
            input_name = "audio_waveform" if "audio_waveform" in input_names else self.session.input_names[0]
            feed = {input_name: audio.reshape(1, 1, -1).astype(np.float32)}

        outputs = self.session.run(feed)
        codes = np.asarray(next(iter(outputs.values())), dtype=np.int64)
        if codes.ndim != 3:
            raise ValueError(f"Speech tokenizer returned unexpected shape: {codes.shape}")
        if codes.shape[1] == 16:
            codes = np.transpose(codes, (0, 2, 1))
        if codes.shape[2] != 16:
            raise ValueError(f"Speech tokenizer returned unexpected codebook shape: {codes.shape}")
        return codes.astype(np.int64)


class QwenOnnxSpeakerEncoder:
    def __init__(self, model_dir: Path, runtime: ONNXRuntimeInfo) -> None:
        providers = make_session_providers(runtime)
        self.session = OrtSession(
            model_dir / "speaker_encoder.onnx", providers, directml_safe="DmlExecutionProvider" in providers
        )

    def encode_wav(self, path: Path) -> np.ndarray:
        import soundfile as sf

        wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
        audio = np.asarray(wav, dtype=np.float32)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if int(sr) != 24000:
            gcd = int(np.gcd(int(sr), 24000))
            audio = resample_poly(audio, 24000 // gcd, int(sr) // gcd).astype(np.float32)
        mel = mel_spectrogram(audio)
        input_name = self.session.input_names[0] if self.session.input_names else "mel_spectrogram"
        outputs = self.session.run({input_name: mel[None, :, :].astype(np.float32)})
        return np.asarray(next(iter(outputs.values())), dtype=np.float32).reshape(-1)


def mel_spectrogram(
    audio: np.ndarray, sample_rate: int = 24000, n_fft: int = 1024, hop: int = 256, n_mels: int = 128
) -> np.ndarray:
    pad = (n_fft - hop) // 2
    if audio.shape[0] > 1:
        audio = np.pad(audio, (pad, pad), mode="reflect")
    else:
        audio = np.pad(audio, (pad, pad), mode="constant")
    window = np.hanning(n_fft + 1)[:-1].astype(np.float32)
    frames = max(1, 1 + (audio.shape[0] - n_fft) // hop)
    filters = mel_filter_bank(n_mels, n_fft // 2 + 1, sample_rate)
    spec = np.zeros((frames, n_mels), dtype=np.float32)
    for frame in range(frames):
        start = frame * hop
        chunk = np.zeros(n_fft, dtype=np.float32)
        take = min(n_fft, audio.shape[0] - start)
        if take > 0:
            chunk[:take] = audio[start : start + take]
        fft = np.fft.rfft(chunk * window)
        magnitude = np.sqrt(np.real(fft) ** 2 + np.imag(fft) ** 2 + 1e-9)
        mel = filters @ magnitude
        spec[frame] = np.log(np.maximum(mel, 1e-5))
    return spec.astype(np.float32)


def mel_filter_bank(
    n_mels: int, n_freqs: int, sample_rate: int, f_min: float = 0.0, f_max: float = 12000.0
) -> np.ndarray:
    def hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
        return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)

    def mel_to_hz(mel: np.ndarray) -> np.ndarray:
        return 700.0 * (np.power(10.0, mel / 2595.0) - 1.0)

    mel_points = np.linspace(float(hz_to_mel(f_min)), float(hz_to_mel(f_max)), n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    bin_points = hz_points / (sample_rate / (2.0 * (n_freqs - 1)))
    filters = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(n_mels):
        left, center, right = bin_points[m], bin_points[m + 1], bin_points[m + 2]
        enorm = 2.0 / max(hz_points[m + 2] - hz_points[m], 1e-12)
        for k in range(n_freqs):
            if left <= k <= center and center > left:
                filters[m, k] = enorm * (k - left) / (center - left)
            elif center < k <= right and right > center:
                filters[m, k] = enorm * (right - k) / (right - center)
    return filters


class QwenOnnxPipeline:
    def __init__(self, model_dir: Path, runtime: ONNXRuntimeInfo) -> None:
        self.model_dir = model_dir
        missing = validate_elbruno_model_dir(model_dir)
        if missing:
            formatted = ", ".join(missing)
            raise FileNotFoundError(f"ONNX model directory is missing required files: {formatted}")
        self.runtime = runtime
        self.tokenizer = QwenOnnxTokenizer(model_dir / "tokenizer")
        self.embeddings = QwenOnnxEmbeddings(model_dir / "embeddings")
        self.language_model = QwenOnnxLanguageModel(model_dir, self.embeddings, runtime)
        self.vocoder = QwenOnnxVocoder(model_dir, runtime)
        self.speaker_encoder: QwenOnnxSpeakerEncoder | None = None
        self.speech_tokenizer: QwenOnnxSpeechTokenizer | None = None

    @property
    def sample_rate(self) -> int:
        return self.vocoder.sample_rate

    def synthesize(
        self,
        *,
        text: str,
        speaker: str | None,
        instruct: str | None,
        language: str,
        max_new_tokens: int,
        temperature: float,
        top_k: int,
        top_p: float,
        repetition_penalty: float,
        ref_audio: Path | None = None,
        ref_text: str | None = None,
    ) -> np.ndarray:
        speaker_embedding = None
        ref_token_ids = None
        ref_audio_codes = None
        if ref_audio is not None:
            speaker_encoder_path = self.model_dir / "speaker_encoder.onnx"
            if not speaker_encoder_path.exists():
                raise ValueError("ONNX voice cloning requires the Base ONNX model with speaker_encoder.onnx")
            if self.speaker_encoder is None:
                self.speaker_encoder = QwenOnnxSpeakerEncoder(self.model_dir, self.runtime)
            speaker_embedding = self.speaker_encoder.encode_wav(ref_audio)
            if ref_text:
                if self.speech_tokenizer is None:
                    self.speech_tokenizer = QwenOnnxSpeechTokenizer(self.model_dir, self.runtime)
                ref_audio_codes = self.speech_tokenizer.encode_wav(ref_audio)
                ref_token_ids = self.tokenizer.build_reference_prompt(ref_text)
            speaker = None
            instruct = None

        token_ids = self.tokenizer.build_assistant_prompt(text)
        instruct_ids = self.tokenizer.build_instruct_prompt(instruct)
        codes = self.language_model.generate(
            token_ids,
            instruct_ids=instruct_ids,
            speaker=speaker,
            language=language,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            speaker_embedding=speaker_embedding,
            ref_token_ids=ref_token_ids,
            ref_audio_codes=ref_audio_codes,
        )
        return self.vocoder.decode(codes)

    def synthesize_stream(
        self,
        *,
        text: str,
        speaker: str | None,
        instruct: str | None,
        language: str,
        max_new_tokens: int,
        temperature: float,
        top_k: int,
        top_p: float,
        repetition_penalty: float,
        ref_audio: Path | None = None,
        ref_text: str | None = None,
        emit_frames: int = 8,
        left_context_frames: int = 12,
        right_context_frames: int = 6,
    ) -> Iterator[np.ndarray]:
        speaker_embedding = None
        ref_token_ids = None
        ref_audio_codes = None
        if ref_audio is not None:
            speaker_encoder_path = self.model_dir / "speaker_encoder.onnx"
            if not speaker_encoder_path.exists():
                raise ValueError("ONNX voice cloning requires the Base ONNX model with speaker_encoder.onnx")
            if self.speaker_encoder is None:
                self.speaker_encoder = QwenOnnxSpeakerEncoder(self.model_dir, self.runtime)
            speaker_embedding = self.speaker_encoder.encode_wav(ref_audio)
            if ref_text:
                if self.speech_tokenizer is None:
                    self.speech_tokenizer = QwenOnnxSpeechTokenizer(self.model_dir, self.runtime)
                ref_audio_codes = self.speech_tokenizer.encode_wav(ref_audio)
                ref_token_ids = self.tokenizer.build_reference_prompt(ref_text)
            speaker = None
            instruct = None

        token_ids = self.tokenizer.build_assistant_prompt(text)
        instruct_ids = self.tokenizer.build_instruct_prompt(instruct)
        code_chunks = self.language_model.generate_stream(
            token_ids,
            instruct_ids=instruct_ids,
            speaker=speaker,
            language=language,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            speaker_embedding=speaker_embedding,
            ref_token_ids=ref_token_ids,
            ref_audio_codes=ref_audio_codes,
            yield_every_frames=emit_frames,
        )
        yield from self.vocoder.stream_decode(
            code_chunks,
            emit_frames=emit_frames,
            left_context_frames=left_context_frames,
            right_context_frames=right_context_frames,
        )
