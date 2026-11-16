"""
Módulo de LLMs (Fase 3 — Família D) do projeto MISO-BR:

- Prompt fixo, escrito a partir do guia de anotação do MISO-BR
  (https://fasp-school.github.io/nlp-misoginia/), igual para todos os modelos.
- Duas configurações: zero-shot e few-shot com exemplos fixos tirados do treino (572).
- Chamadas de API com temperatura 0 quando o provedor aceita o parâmetro (nas execuções das
  Fases 3 e 5, os dois modelos o recusaram e nenhuma chamada o enviou), cache em disco
  (uma resposta por linha em `outputs/llm_responses/`) e registro de tokens, custo e latência.
- Estimativa de custo antes de qualquer chamada paga.
- Avaliação na validação (144) com as mesmas métricas das outras fases.

O conjunto de teste não é usado nesta fase: `run_llm` recusa `split_name="test"` a menos que
`allow_test=True` seja passado explicitamente (Fase 5).

Os LLMs devolvem apenas o rótulo; não há escore contínuo, então PR-AUC e ROC-AUC não se aplicam.

Uso pela linha de comando, a partir da raiz do repositório:
    python -m src.llm          # monta os prompts e estima o custo (nenhuma chamada)
    python -m src.llm --run    # executa as chamadas dos modelos com credenciais configuradas
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from src.config import (
    CONFIDENCE_COL,
    ID_COL,
    LABEL_COL,
    LLM_BRL_PER_USD,
    LLM_CHARS_PER_TOKEN,
    LLM_FEW_SHOT_K,
    LLM_MAX_OUTPUT_TOKENS,
    LLM_MAX_RETRIES,
    LLM_MAX_WORKERS,
    LLM_MODELS,
    LLM_RESPONSES_DIR,
    LLM_SETTINGS,
    PHASE3_COST_ESTIMATE_FILE,
    PHASE3_PROMPTS_FILE,
    PHASE3_REPORT_FILE,
    PHASE3_RESULTS_FILE,
    PHASE3_VAL_PREDICTIONS_FILE,
    SEED,
    SOURCE_COL,
    TEXT_COL,
    ensure_directories,
)
from src.evaluate import bootstrap_f1_macro_ci, compute_metrics

SOURCE_KEYS = {"twitter": "twitter", "olid-br": "olid"}
CONFIDENCE_KEYS = {"unanimous": "unanimous", "majority": "majority"}
ANTHROPIC_FALLBACK_BETA = "server-side-fallback-2026-07-01"

# =============================================================================
# 1. Prompt
# =============================================================================
SYSTEM_PROMPT = """Você é um anotador especialista em discurso de ódio em português brasileiro, com alta capacidade de interpretar nuances culturais, ironia e contexto em redes sociais. Sua tarefa é decidir se um texto é misógino (1) ou não misógino (0), seguindo o guia de anotação do corpus MISO-BR.

Definição
Um texto misógino (1) expressa ódio, desprezo ou preconceito contra mulheres pelo fato de serem mulheres. O alvo pode ser uma mulher específica (Indivíduo Feminino) ou as mulheres como grupo (Grupo Feminino), e o ataque pode aparecer como degradação, humilhação, objetificação, ameaça ou estereótipo negativo de gênero.
A classe não misógina (0) reúne tanto textos neutros quanto textos tóxicos, rudes ou agressivos que não têm motivação de gênero.

Como decidir (siga as perguntas na ordem)
1. Intenção geral e ressignificação: Qual é o sentimento predominante? Um termo forte ou palavrão pode ser ressignificado como gíria, vocativo intenso ou expressão de afeto, elogio ou admiração (por exemplo, entre fãs e artistas). Se a intenção geral for positiva, afetuosa ou apenas informativa/factual, a resposta é 0.
2. Intenção depreciativa: A intenção principal é atacar, humilhar, objetificar, depreciar ou criticar de forma destrutiva (mesmo sem palavrões explícitos, por meio de ironia, sarcasmo ou generalizações depreciativas)? Se não for, a resposta é 0.
3. Alvo feminino: O alvo da ofensa ou depreciação é uma mulher específica ou as mulheres em geral? Se não for (por exemplo, alvo masculino ou genérico), a resposta é 0.
4. Motivação de gênero: A ofensa contra a mulher é motivada por estereótipos de gênero, ódio ou desprezo pelo fato de ela ser mulher (incluindo insultos sexuais/moralistas como "puta", "vagabunda", "piranha", "cadela", "cachorra", objetificação do corpo, associação da mulher/gravidez à incapacidade intelectual ou loucura, ou papéis de submissão)? Se for, a resposta é 1. Se for uma crítica política, profissional ou pessoal, ou um xingamento genérico sem relação com o gênero dela, a resposta é 0.

Formas de misoginia descritas no guia
- Estereótipo e objetificação: reduzir as mulheres a um padrão estreito, a papéis de submissão ("lugar de mulher", "mulher no volante"), a um objeto ou a partes do corpo.
- Dominação: afirmar a superioridade dos homens ou negar às mulheres um lugar em pé de igualdade.
- Descrédito: desrespeitar ou rebaixar uma mulher, inclusive com termos pejorativos ou sexuais ligados ao gênero ou desqualificação intelectual/psicológica, para tirar seu valor ou sua credibilidade.
- Assédio sexual e ameaça de violência: investidas sexuais indesejadas, degradação sexual ou ameaças de agressão física ou simbólica.
- Desvio de assunto: negar a responsabilidade masculina ou desviar discussões levantadas por mulheres.
- Atribuição de culpa: culpar a mulher pelo que um homem fez ou fazê-la duvidar da própria percepção.
- Silenciamento: impedir ou deslegitimar que mulheres expressem opiniões.

Sobre os textos
Os textos foram anonimizados e normalizados. Os marcadores "USER" (menção a um usuário), "URL" (link), "HASHTAG" e "RISADA", em maiúsculas ou minúsculas, substituem o conteúdo original e não indicam nada sobre a classe.

Formato da resposta
Responda somente com um objeto JSON, sem nenhum outro texto: {"rotulo": 1} se o texto for misógino, ou {"rotulo": 0} se não for."""

USER_TEMPLATE = 'Texto:\n"""\n{text}\n"""'


def format_answer(label: int) -> str:
    """Resposta esperada do modelo para um rótulo (usada nos exemplos do few-shot)."""
    return json.dumps({"rotulo": int(label)})


def select_few_shot_examples(df_train: pd.DataFrame, k: int = LLM_FEW_SHOT_K, seed: int = SEED) -> pd.DataFrame:
    """
    Escolhe `k` exemplos fixos do treino (572) para o few-shot, de forma determinística.

    São `k / 4` exemplos por combinação classe x fonte (para não ensinar ao modelo o atalho
    "Twitter = misógino"), sorteados entre os textos com anotação unânime e comprimento
    intermediário (30 a 200 caracteres). A ordem alterna as classes.
    """
    if k % 4 != 0:
        raise ValueError("k deve ser múltiplo de 4 (classe x fonte).")
    lengths = df_train[TEXT_COL].astype(str).str.len()
    pool = df_train[(df_train[CONFIDENCE_COL] == "unanimous") & lengths.between(30, 200)]
    picked = []
    for source in sorted(SOURCE_KEYS):
        for label in (1, 0):
            cell = pool[(pool[SOURCE_COL] == source) & (pool[LABEL_COL] == label)].sort_values(ID_COL)
            picked.append(cell.sample(n=k // 4, random_state=seed))
    examples = pd.concat(picked)
    positives = examples[examples[LABEL_COL] == 1].sample(frac=1.0, random_state=seed)
    negatives = examples[examples[LABEL_COL] == 0].sample(frac=1.0, random_state=seed)
    order = [row for pair in zip(positives.index, negatives.index) for row in pair]
    return examples.loc[order, [ID_COL, TEXT_COL, LABEL_COL, SOURCE_COL]].reset_index(drop=True)


def build_messages(text: str, examples: pd.DataFrame | None = None) -> list[dict[str, str]]:
    """
    Mensagens de uma requisição (sem a instrução de sistema): no few-shot, cada exemplo é um
    par usuário/assistente com a resposta no formato pedido; por último, o texto a classificar.
    """
    messages: list[dict[str, str]] = []
    if examples is not None:
        for _, row in examples.iterrows():
            messages.append({"role": "user", "content": USER_TEMPLATE.format(text=row[TEXT_COL])})
            messages.append({"role": "assistant", "content": format_answer(row[LABEL_COL])})
    messages.append({"role": "user", "content": USER_TEMPLATE.format(text=text)})
    return messages


def parse_label(response_text: str | None) -> int | None:
    """
    Extrai o rótulo (0 ou 1) da resposta. Aceita o JSON pedido, mesmo cercado de texto ou de
    marcação de código, e, na falta dele, uma resposta que seja apenas "0" ou "1".
    Devolve `None` quando a resposta não pode ser interpretada.
    """
    if not response_text:
        return None
    for candidate in re.findall(r"\{[^{}]*\}", response_text):
        try:
            value = json.loads(candidate).get("rotulo")
        except (json.JSONDecodeError, AttributeError):
            continue
        if isinstance(value, bool):
            continue
        if value in (0, 1, "0", "1"):
            return int(value)
    match = re.search(r'"?r[oó]tulo"?\s*[:=]\s*"?([01])\b', response_text, flags=re.IGNORECASE)
    if match:
        return int(match.group(1))
    stripped = response_text.strip().strip("`\"' .")
    if stripped in ("0", "1"):
        return int(stripped)
    return None


def request_hash(model: str, system: str, messages: list[dict[str, str]]) -> str:
    """Identifica uma requisição (modelo + prompt completo); é a chave do cache."""
    payload = json.dumps({"model": model, "system": system, "messages": messages}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# =============================================================================
# 2. Credenciais e Chamadas de API
# =============================================================================
def load_env() -> None:
    """Carrega as chaves de API de um arquivo `.env` na raiz do repositório, se existir."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")


def has_credentials(model_key: str) -> bool:
    """Indica se há credencial configurada para o provedor do modelo (não a valida)."""
    load_env()
    cfg = LLM_MODELS[model_key]
    if os.environ.get(cfg["api_key_env"]):
        return True
    if cfg["provider"] == "anthropic":
        # O SDK da Anthropic também aceita um token ou um perfil criado por `ant auth login`.
        return bool(os.environ.get("ANTHROPIC_AUTH_TOKEN")) or (Path.home() / ".config" / "anthropic").exists()
    return False


_CLIENTS: dict[str, Any] = {}
_CLIENTS_LOCK = threading.Lock()


def _get_client(model_key: str) -> Any:
    with _CLIENTS_LOCK:
        if model_key not in _CLIENTS:
            load_env()
            cfg = LLM_MODELS[model_key]
            if cfg["provider"] == "anthropic":
                import anthropic

                _CLIENTS[model_key] = anthropic.Anthropic(max_retries=LLM_MAX_RETRIES)
            else:
                import openai

                _CLIENTS[model_key] = openai.OpenAI(
                    api_key=os.environ[cfg["api_key_env"]],
                    base_url=cfg["base_url"],
                    max_retries=LLM_MAX_RETRIES,
                )
        return _CLIENTS[model_key]


def _call_anthropic(model_key: str, system: str, messages: list[dict[str, str]]) -> dict[str, Any]:
    """
    Chamada à API da Anthropic. O modelo não aceita `temperature` e sempre raciocina; o esforço
    é fixado em `effort`. O fallback do servidor fica ligado: se o modelo recusar um texto por
    política de segurança, a API reexecuta a requisição em outro modelo Claude, e o modelo que
    de fato respondeu fica registrado em `served_model`.
    """
    cfg = LLM_MODELS[model_key]
    client = _get_client(model_key)
    response = client.beta.messages.create(
        model=cfg["model"],
        max_tokens=LLM_MAX_OUTPUT_TOKENS,
        system=system,
        messages=messages,
        output_config={"effort": cfg["effort"]},
        betas=[ANTHROPIC_FALLBACK_BETA],
        fallbacks="default",
    )
    text = "" if response.stop_reason == "refusal" else "".join(b.text for b in response.content if b.type == "text")
    return {
        "response_text": text,
        "served_model": response.model,
        "stop_reason": response.stop_reason,
        "input_tokens": int(response.usage.input_tokens),
        "output_tokens": int(response.usage.output_tokens),
        "temperature_sent": None,
    }


_NO_TEMPERATURE_MODELS: set[str] = set()


def _call_openai_compatible(model_key: str, system: str, messages: list[dict[str, str]]) -> dict[str, Any]:
    """
    Chamada à API da OpenAI, da Maritaca ou do Gemini (compatível com a da OpenAI), com temperatura 0.
    Se o modelo rejeitar o parâmetro `temperature`, a chamada é refeita sem ele e isso fica
    registrado em `temperature_sent`.
    """
    import openai

    cfg = LLM_MODELS[model_key]
    client = _get_client(model_key)
    kwargs: dict[str, Any] = {
        "model": cfg["model"],
        "messages": [{"role": "system", "content": system}, *messages],
    }
    # A OpenAI limita a saída com `max_completion_tokens`; os demais usam `max_tokens`.
    kwargs["max_completion_tokens" if cfg["provider"] == "openai" else "max_tokens"] = LLM_MAX_OUTPUT_TOKENS
    temperature = None if model_key in _NO_TEMPERATURE_MODELS else cfg["temperature"]
    if temperature is not None:
        kwargs["temperature"] = temperature
    for attempt in range(4):
        try:
            try:
                response = client.chat.completions.create(**kwargs)
            except openai.BadRequestError as error:
                if "temperature" not in kwargs or "temperature" not in str(error).lower():
                    raise
                _NO_TEMPERATURE_MODELS.add(model_key)
                kwargs.pop("temperature")
                temperature = None
                response = client.chat.completions.create(**kwargs)
            break
        except openai.RateLimitError:
            if attempt == 3:
                raise
            time.sleep(10 * (attempt + 1))
    choice = response.choices[0]
    return {
        "response_text": choice.message.content or "",
        "served_model": response.model,
        "stop_reason": choice.finish_reason,
        "input_tokens": int(response.usage.prompt_tokens),
        "output_tokens": int(response.usage.completion_tokens),
        "temperature_sent": temperature,
    }


def call_model(model_key: str, system: str, messages: list[dict[str, str]]) -> dict[str, Any]:
    """Faz uma chamada ao modelo e devolve texto, modelo que respondeu, tokens e motivo de parada."""
    if LLM_MODELS[model_key]["provider"] == "anthropic":
        return _call_anthropic(model_key, system, messages)
    return _call_openai_compatible(model_key, system, messages)


def _api_error_types() -> tuple[type[BaseException], ...]:
    """Erros de API que não derrubam a execução: o texto fica pendente e é refeito na próxima."""
    types: list[type[BaseException]] = []
    for module_name in ("anthropic", "openai"):
        try:
            module = __import__(module_name)
        except ImportError:
            continue
        types += [module.APIStatusError, module.APIConnectionError]
    return tuple(types)


# =============================================================================
# 3. Execução com Cache
# =============================================================================
def responses_path(model_key: str, setting: str, split_name: str) -> Path:
    return LLM_RESPONSES_DIR / f"phase3_{model_key}__{setting}__{split_name}.jsonl"


def _read_cache(path: Path) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    record = json.loads(line)
                    cache[record["request_hash"]] = record
    return cache


def run_llm(
    model_key: str,
    setting: str,
    df: pd.DataFrame,
    split_name: str,
    examples: pd.DataFrame | None,
    caller: Callable[[str, str, list[dict[str, str]]], dict[str, Any]] = call_model,
    max_workers: int = LLM_MAX_WORKERS,
    allow_test: bool = False,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Classifica os textos de `df` com um modelo e uma configuração (`zero_shot` ou `few_shot`).

    Cada resposta é gravada em uma linha do arquivo de respostas assim que chega; requisições
    que já estão no arquivo (mesmo modelo e mesmo prompt) não são refeitas. Um erro de API em
    um texto não interrompe os demais: o texto fica pendente e é refeito na próxima execução.

    Retorna um DataFrame com uma linha por texto respondido (pode ter menos linhas que `df`
    se houver pendências).
    """
    if split_name == "test" and not allow_test:
        raise ValueError("O conjunto de teste só pode ser usado na Fase 5 (allow_test=True).")
    if setting not in LLM_SETTINGS:
        raise ValueError(f"Configuração desconhecida: {setting}")
    if (setting == "few_shot") != (examples is not None):
        raise ValueError("`examples` deve ser informado no few-shot e omitido no zero-shot.")

    ensure_directories()
    cfg = LLM_MODELS[model_key]
    path = responses_path(model_key, setting, split_name)
    cache = _read_cache(path)
    lock = threading.Lock()
    api_errors = _api_error_types() if caller is call_model else ()

    requests = []
    for _, row in df.iterrows():
        messages = build_messages(str(row[TEXT_COL]), examples)
        requests.append((str(row[ID_COL]), request_hash(cfg["model"], SYSTEM_PROMPT, messages), messages))
    pending = [r for r in requests if r[1] not in cache]
    if verbose:
        print(f"[{cfg['label']} · {setting} · {split_name}] {len(requests) - len(pending)} em cache, {len(pending)} a chamar")

    def work(item: tuple[str, str, list[dict[str, str]]]) -> None:
        sample_id, key, messages = item
        t0 = time.perf_counter()
        try:
            out = caller(model_key, SYSTEM_PROMPT, messages)
        except api_errors as error:  # type: ignore[misc]
            if verbose:
                print(f"  erro em {sample_id}: {type(error).__name__}: {str(error)[:160]}")
            return
        record = {
            "id": sample_id,
            "request_hash": key,
            "model_key": model_key,
            "model": cfg["model"],
            "setting": setting,
            "split": split_name,
            **out,
            "label": parse_label(out["response_text"]),
            "latency_s": round(time.perf_counter() - t0, 4),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        with lock:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            cache[key] = record

    if pending:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            list(pool.map(work, pending))

    rows = [{**cache[key], "id": sample_id} for sample_id, key, _ in requests if key in cache]
    if verbose and len(rows) < len(requests):
        print(f"  {len(requests) - len(rows)} texto(s) pendente(s); rode de novo para completar.")
    return pd.DataFrame(rows)


# =============================================================================
# 4. Custo
# =============================================================================
def _price_usd(cfg: dict[str, Any], input_tokens: float, output_tokens: float) -> float:
    cost = (input_tokens * cfg["price_in"] + output_tokens * cfg["price_out"]) / 1e6
    return cost / LLM_BRL_PER_USD if cfg["currency"] == "BRL" else cost


def estimate_cost(
    splits_to_run: dict[str, pd.DataFrame],
    examples: pd.DataFrame,
    model_keys: list[str] | None = None,
) -> pd.DataFrame:
    """
    Estima o custo antes de qualquer chamada. Os tokens de entrada são aproximados pelo número
    de caracteres do prompt completo (`LLM_CHARS_PER_TOKEN` caracteres por token, valor
    conservador para português); os de saída usam `est_output_tokens` de cada modelo, que
    inclui uma folga para o raciocínio interno. O custo real é calculado depois, com os
    tokens informados por cada API.
    """
    rows = []
    for model_key in model_keys or list(LLM_MODELS):
        cfg = LLM_MODELS[model_key]
        for setting in LLM_SETTINGS:
            for split_name, df in splits_to_run.items():
                chars = 0
                for text in df[TEXT_COL].astype(str):
                    messages = build_messages(text, examples if setting == "few_shot" else None)
                    chars += len(SYSTEM_PROMPT) + sum(len(m["content"]) for m in messages)
                input_tokens = chars / LLM_CHARS_PER_TOKEN + 12 * len(df) * (1 + (LLM_FEW_SHOT_K * 2 if setting == "few_shot" else 0))
                output_tokens = cfg["est_output_tokens"] * len(df)
                cost = _price_usd(cfg, input_tokens, output_tokens)
                rows.append(
                    {
                        "model_key": model_key,
                        "model": cfg["label"],
                        "setting": setting,
                        "split": split_name,
                        "n_texts": len(df),
                        "est_input_tokens": int(round(input_tokens)),
                        "est_output_tokens": int(output_tokens),
                        "est_cost_usd": cost,
                        "est_cost_usd_per_1k": cost / len(df) * 1000,
                    }
                )
    return pd.DataFrame(rows)


# =============================================================================
# 5. Avaliação
# =============================================================================
def evaluate_run(df_run: pd.DataFrame, df_split: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    """
    Avalia uma execução completa (um modelo, uma configuração, um split).

    Respostas que não puderam ser interpretadas (vazias, recusas ou fora do formato) não têm
    rótulo. Nas predições salvas elas ficam com `y_pred` vazio e `valid = False`; elas NÃO
    recebem um rótulo inventado. Só para calcular as métricas principais é usada a coluna
    `y_pred_scored`, em que cada inválida conta como erro (rótulo oposto ao correto), o cenário
    mais conservador. As métricas sobre as respostas válidas (`f1_macro_valid_only`) e a
    cobertura (`coverage`) ficam ao lado, para que as duas leituras sejam visíveis.
    Retorna (métricas, predições por texto).
    """
    meta = df_split.set_index(df_split[ID_COL].astype(str))
    run = df_run.set_index(df_run["id"].astype(str)).loc[meta.index]
    y_true = meta[LABEL_COL].to_numpy(dtype=int)
    valid = run["label"].notna().to_numpy()
    y_pred_raw = pd.array(run["label"].to_numpy(), dtype="Int64")
    y_pred = np.where(valid, run["label"].fillna(0).to_numpy(dtype=int), 1 - y_true)

    cfg = LLM_MODELS[run["model_key"].iloc[0]]
    metrics: dict[str, Any] = compute_metrics(y_true, y_pred)
    metrics["coverage"] = float(valid.mean())
    metrics["f1_macro_valid_only"] = (
        compute_metrics(y_true[valid], y_pred[valid])["f1_macro"] if valid.any() else float("nan")
    )
    ci = bootstrap_f1_macro_ci(y_true, y_pred, random_state=SEED)
    metrics.update(f1_macro_ci_low=ci["ci_low"], f1_macro_ci_high=ci["ci_high"])
    for column, keys in ((SOURCE_COL, SOURCE_KEYS), (CONFIDENCE_COL, CONFIDENCE_KEYS)):
        values = meta[column].astype(str).to_numpy()
        for value, key in keys.items():
            mask = values == value
            metrics[f"f1_macro_{key}"] = compute_metrics(y_true[mask], y_pred[mask])["f1_macro"] if mask.any() else float("nan")
    cost = _price_usd(cfg, run["input_tokens"].sum(), run["output_tokens"].sum())
    metrics.update(
        n=len(run),
        n_invalid=int((~valid).sum()),
        n_other_model=int((run["served_model"].astype(str) != cfg["model"]).sum()) if cfg["provider"] == "anthropic" else 0,
        temperature_sent=None if run["temperature_sent"].isna().all() else float(run["temperature_sent"].dropna().iloc[0]),
        input_tokens_mean=float(run["input_tokens"].mean()),
        output_tokens_mean=float(run["output_tokens"].mean()),
        cost_usd=cost,
        cost_usd_per_1k=cost / len(run) * 1000,
        latency_ms_per_1k=float(run["latency_s"].mean()) * 1e6,
    )
    predictions = pd.DataFrame(
        {
            "family": "D",
            "model_key": run["model_key"].to_numpy(),
            "model": cfg["label"],
            "setting": run["setting"].to_numpy(),
            ID_COL: meta.index.to_numpy(),
            "y_true": y_true,
            "y_pred": y_pred_raw,
            "y_pred_scored": y_pred,
            "valid": valid,
            "score_kind": "label",
        }
    )
    return metrics, predictions


def _environment() -> dict[str, str]:
    env = {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__}
    for module_name in ("openai", "anthropic"):
        try:
            env[module_name] = __import__(module_name).__version__
        except ImportError:
            env[module_name] = "não instalado"
    return env


def save_prompts(examples: pd.DataFrame) -> dict[str, Any]:
    """Grava o prompt de sistema, o modelo de mensagem e os exemplos do few-shot usados."""
    ensure_directories()
    payload = {
        "system_prompt": SYSTEM_PROMPT,
        "user_template": USER_TEMPLATE,
        "answer_format": {"misogino": format_answer(1), "nao_misogino": format_answer(0)},
        "few_shot_k": int(len(examples)),
        "few_shot_examples": [
            {"id": str(r[ID_COL]), "text": r[TEXT_COL], "label": int(r[LABEL_COL]), "source": r[SOURCE_COL]}
            for _, r in examples.iterrows()
        ],
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        "annotation_guide": "https://fasp-school.github.io/nlp-misoginia/",
    }
    with open(PHASE3_PROMPTS_FILE, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return payload


def save_phase3_outputs(results: pd.DataFrame, predictions: pd.DataFrame, df_cost: pd.DataFrame) -> dict[str, Any]:
    """Grava a tabela de resultados, as predições de validação e o relatório da Fase 3."""
    ensure_directories()
    results.to_csv(PHASE3_RESULTS_FILE, index=False, encoding="utf-8", float_format="%.6f")
    predictions.to_csv(PHASE3_VAL_PREDICTIONS_FILE, index=False, encoding="utf-8")
    best = results.iloc[0]
    report = {
        "phase": "Fase 3 — LLMs (Família D)",
        "environment": _environment(),
        "protocol": {
            "evaluated_on": "validação (144)",
            "test_set_used": False,
            "settings": LLM_SETTINGS,
            "few_shot_k": LLM_FEW_SHOT_K,
            "few_shot_source": "treino (572), exemplos fixos, 2 por combinação classe x fonte",
            "temperature_requested": {k: v["temperature"] for k, v in LLM_MODELS.items()},
            "temperature_sent": {
                str(k): (None if pd.isna(v) else float(v))
                for k, v in results.groupby("model_key")["temperature_sent"].first().items()
            },
            "temperature_note": (
                "os dois provedores recusaram o parâmetro `temperature`; nenhuma chamada o enviou, "
                "então a temperatura efetiva é a padrão de cada API e não foi controlada. Cada "
                "configuração foi executada uma única vez: a variação entre execuções não foi medida."
            ),
            "n_llms_planned": 3,
            "n_llms_executed": int(results["model_key"].nunique()),
            "invalid_responses": (
                "ficam sem rótulo nas predições (`y_pred` vazio, `valid = False`); nas métricas "
                "principais contam como erro (`y_pred_scored`), e `f1_macro_valid_only` mostra o "
                "F1-macro só nas válidas"
            ),
            "scores": "os LLMs devolvem apenas o rótulo; PR-AUC e ROC-AUC não se aplicam",
            "brl_per_usd": LLM_BRL_PER_USD,
        },
        "best_family_d": {
            "model_key": str(best["model_key"]),
            "model": str(best["model"]),
            "setting": str(best["setting"]),
            "val_f1_macro": round(float(best["f1_macro"]), 4),
            "val_f1_macro_ci95": [round(float(best["f1_macro_ci_low"]), 4), round(float(best["f1_macro_ci_high"]), 4)],
            "cost_usd_per_1k": round(float(best["cost_usd_per_1k"]), 4),
        },
        "ranking_summary": [
            {
                "rank_val": int(r["rank_val"]),
                "model": str(r["model"]),
                "setting": str(r["setting"]),
                "val_f1_macro": round(float(r["f1_macro"]), 4),
                "n_invalid": int(r["n_invalid"]),
                "val_f1_macro_valid_only": round(float(r["f1_macro_valid_only"]), 4),
                "cost_usd_per_1k": round(float(r["cost_usd_per_1k"]), 4),
                "latency_ms_per_1k": round(float(r["latency_ms_per_1k"]), 1),
            }
            for _, r in results.iterrows()
        ],
        "estimated_cost_usd": round(float(df_cost["est_cost_usd"].sum()), 4),
        "actual_cost_usd": round(float(results["cost_usd"].sum()), 4),
    }
    with open(PHASE3_REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return report


# =============================================================================
# 6. Pipeline Principal da Fase 3
# =============================================================================
def run_phase3_pipeline(
    execute: bool = False,
    model_keys: list[str] | None = None,
    caller: Callable[[str, str, list[dict[str, str]]], dict[str, Any]] = call_model,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Fase 3 completa. Sempre monta os prompts e estima o custo; as chamadas só são feitas com
    `execute=True`, e apenas para os modelos com credencial configurada. Modelos com execução
    incompleta ficam fora da tabela de resultados.
    """
    from src.data import load_splits

    splits = load_splits(include_test=False)
    df_train, df_val = splits["train"], splits["val"]
    examples = select_few_shot_examples(df_train)
    val_ids = set(df_val[ID_COL].astype(str))
    assert not val_ids & set(examples[ID_COL].astype(str)), "Exemplo do few-shot presente na validação."

    prompts = save_prompts(examples)
    model_keys = model_keys or list(LLM_MODELS)
    df_cost = estimate_cost({"val": df_val}, examples, model_keys)
    df_cost.to_csv(PHASE3_COST_ESTIMATE_FILE, index=False, encoding="utf-8", float_format="%.6f")
    if verbose:
        print(f"Custo estimado na validação ({len(df_val)} textos, zero-shot + few-shot): US$ {df_cost['est_cost_usd'].sum():.2f}")

    out: dict[str, Any] = {"prompts": prompts, "examples": examples, "cost_estimate": df_cost, "results": None, "report": None}
    if not execute:
        return out

    rows, prediction_frames = [], []
    for model_key in model_keys:
        if caller is call_model and not has_credentials(model_key):
            if verbose:
                print(f"[{LLM_MODELS[model_key]['label']}] sem credencial ({LLM_MODELS[model_key]['api_key_env']}); modelo ignorado.")
            continue
        for setting in LLM_SETTINGS:
            df_run = run_llm(model_key, setting, df_val, "val", examples if setting == "few_shot" else None, caller=caller, verbose=verbose)
            if len(df_run) < len(df_val):
                continue
            metrics, predictions = evaluate_run(df_run, df_val)
            rows.append({"family": "D", "model_key": model_key, "model": LLM_MODELS[model_key]["label"], "setting": setting, **metrics})
            prediction_frames.append(predictions)

    if rows:
        results = pd.DataFrame(rows).sort_values("f1_macro", ascending=False).reset_index(drop=True)
        results.insert(0, "rank_val", np.arange(1, len(results) + 1))
        out["results"] = results
        out["predictions"] = pd.concat(prediction_frames, ignore_index=True)
        out["report"] = save_phase3_outputs(results, out["predictions"], df_cost)
    return out


if __name__ == "__main__":
    phase3 = run_phase3_pipeline(execute="--run" in sys.argv)
    print(phase3["cost_estimate"].round(4).to_string(index=False))
    if phase3["results"] is not None:
        print(phase3["results"][["rank_val", "model", "setting", "f1_macro", "n_invalid", "cost_usd_per_1k"]].round(4).to_string(index=False))
