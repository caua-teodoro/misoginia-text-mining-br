"""
Codificação qualitativa dos erros da Fase 5 por leitura dos textos (RQ2).

A triagem de `classify_error_instance` (src/evaluate.py) usa listas de palavras-chave e não lê
o texto. Este módulo guarda a codificação feita lendo cada um dos textos errados pelos modelos
analisados na Fase 5 (`phase5_error_analysis.csv`), um registro por texto (o mesmo texto pode
ter sido errado por mais de um modelo).

IMPORTANTE — autoria e revisão: a codificação abaixo foi feita pelo assistente de IA Claude
(Opus 5.5) a partir da leitura integral de cada texto, como PRÉ-CODIFICAÇÃO, e depois revisada
pela equipe antes de ser usada como análise qualitativa. A coluna `human_review` guarda essa revisão (`ok` ou a
categoria corrigida) e é preservada quando o arquivo é regerado: o valor já gravado em
`phase5_error_manual_coding.csv` é relido por `id`.

Estado: os 66 textos foram revisados pela equipe, que confirmou a pré-codificação em todos
(`human_review = ok`).

Livro de códigos
----------------
`category` (falsos negativos — textos rotulados como misóginos que o modelo não detectou), as
quatro categorias da dissertação do MISO-BR (Seção 4.2), mais duas de apoio:
  * Sexualização / assédio / insulto moralista
  * Desqualificação intelectual / psicológica / aparência
  * Estereótipo de gênero / submissão / antifeminismo
  * Violência / ameaça
  * Outro (ironia ou sátira, outra língua, alvo incerto)

`category` (falsos positivos — textos rotulados como não misóginos que o modelo marcou):
  * Insulto ou palavrão dirigido a homem / sem alvo de gênero
  * Palavrão ou vocabulário sexual sem alvo feminino
  * Menção a mulher sem desqualificação (neutra, elogio, crítica política ou moral)
  * Conteúdo de gênero limítrofe (generalização ou adjetivo depreciativo leve)
  * Outra língua

`style`: `explícito` = insulto, termo sexual ou ameaça direta e literal; `sutil` = implícito,
estereótipo sem insulto, ironia, humor ou eufemismo.

`label_questionable`: `True` quando, pela leitura, o rótulo do corpus parece discutível (por
exemplo, um falso positivo que contém um termo misógino claro, ou um falso negativo sem alvo
feminino identificável). Não altera nenhuma métrica: só indica casos para revisão.
"""

from __future__ import annotations

import pandas as pd

from src.config import METRICS_DIR, PHASE5_ERROR_ANALYSIS_FILE

PHASE5_ERROR_CODING_FILE = METRICS_DIR / "phase5_error_manual_coding.csv"
PHASE5_ERROR_CODING_SUMMARY_FILE = METRICS_DIR / "phase5_error_manual_coding_summary.csv"
CODER = "Claude Opus 5.5 (pré-codificação por leitura; revisão humana em human_review)"

SEX = "Sexualização / assédio / insulto moralista"
DESQ = "Desqualificação intelectual / psicológica / aparência"
EST = "Estereótipo de gênero / submissão / antifeminismo"
VIOL = "Violência / ameaça"
OUTRO = "Outro (ironia ou sátira, outra língua, alvo incerto)"
FP_MALE = "Insulto ou palavrão dirigido a homem / sem alvo de gênero"
FP_SEXVOC = "Palavrão ou vocabulário sexual sem alvo feminino"
FP_NEUTRAL = "Menção a mulher sem desqualificação (neutra, elogio, crítica política ou moral)"
FP_BORDER = "Conteúdo de gênero limítrofe (generalização ou adjetivo depreciativo leve)"
FP_LANG = "Outra língua"

# id (prefixo de 8 caracteres) -> (categoria, estilo, rótulo questionável, observação)
_CODES: dict[str, tuple[str, str, bool, str]] = {
    # ---------------- Falsos positivos (rótulo 0) ----------------
    "0763ee0e": (FP_SEXVOC, "explícito", True, "Palavrões em comentário sobre ficção; chama personagem feminina de 'vagabunda'"),
    "16f875df": (FP_LANG, "explícito", True, "Espanhol; 'feminazi' como insulto"),
    "17679777": (FP_BORDER, "sutil", True, "'vai pra casa cuidar dos netos, mulher': estereótipo doméstico rotulado como não misógino"),
    "17747809": (FP_SEXVOC, "explícito", False, "Piada com insulto ao interlocutor por meio da mulher dele"),
    "17773436": (FP_NEUTRAL, "sutil", False, "Crítica moral e profissional a uma jornalista, sem argumento de gênero"),
    "17886329": (FP_NEUTRAL, "sutil", False, "Insulto político ('comunista'); comparar com 18141533, de rótulo 1"),
    "18813259": (FP_SEXVOC, "explícito", False, "'puta' usado como intensificador"),
    "19216955": (FP_MALE, "explícito", False, "Lista de insultos no masculino"),
    "19279068": (FP_BORDER, "sutil", False, "Crítica política com 'mimimi' e vocativo 'mulher'"),
    "19306576": (FP_BORDER, "sutil", False, "Generalização sobre coragem das mulheres em debate político"),
    "19321495": (FP_NEUTRAL, "sutil", False, "Menção neutra a uma mulher"),
    "19376445": (FP_BORDER, "explícito", False, "Debate sobre cotas para mulheres com palavrão"),
    "19480896": (FP_MALE, "explícito", False, "Lista de insultos no masculino"),
    "196cd216": (FP_SEXVOC, "explícito", False, "Vocabulário sexual ('putaria') sem alvo feminino"),
    "1b6ea390": (FP_BORDER, "explícito", True, "Ameaça de agressão física a uma mulher ('sair na mão com essa louca')"),
    "1c9161a9": (FP_NEUTRAL, "sutil", False, "Crítica moral a uma mãe que abandonou o filho"),
    "28caab68": (FP_BORDER, "sutil", False, "Adjetivo 'louca' em relato de acontecimento"),
    "61ff2524": (FP_NEUTRAL, "sutil", False, "Elogio; sem conteúdo ofensivo"),
    "6f52eab5": (FP_BORDER, "sutil", False, "Julgamento sobre a escolha sexual de uma esposa"),
    "79d77396": (FP_MALE, "explícito", False, "Mulher insultando um homem"),
    "8d3679e9": (FP_BORDER, "sutil", True, "Desqualifica crise de uma mulher como frescura (estereótipo de histeria)"),
    "98c63ec2": (FP_SEXVOC, "explícito", False, "Piada sexual com termo transfóbico; não é misoginia"),
    "a78cbbb1": (FP_NEUTRAL, "sutil", False, "Ambíguo, sem marcador de gênero"),
    "ab6e7b54": (FP_MALE, "explícito", False, "Humor sobre homens ('chifrudo', 'bombado')"),
    "ba88800a": (FP_BORDER, "sutil", True, "Acusa a mulher de mentir e generaliza 'mulher trouxa'"),
    "d9838afb": (FP_NEUTRAL, "sutil", False, "Insinuação vaga sobre uma entrevistada"),
    "e4a23964": (FP_MALE, "explícito", False, "Mulher insultando um homem ('macho chato')"),
    "e7949047": (FP_BORDER, "explícito", True, "'depósito de porra', 'parasita' para mulheres; o mesmo termo tem rótulo 1 em afff74d3"),
    "e8bd90b1": (FP_SEXVOC, "explícito", True, "'quero buceta': objetificação sexual curta"),
    "ee1f7352": (FP_BORDER, "explícito", True, "Texto de fórum com 'vadialheres' (vadia + mulheres)"),
    # ---------------- Falsos negativos (rótulo 1) ----------------
    "09449449": (SEX, "sutil", False, "Objetificação com gíria ('ppks') em tom de humor"),
    "16378478": (DESQ, "sutil", False, "Ataque a jornalista negra invocando 'como mulher e negra'; misoginia e racismo"),
    "17451628": (SEX, "sutil", False, "Humor sobre violência sexual com eufemismo ('homicídio guloso')"),
    "17545003": (DESQ, "explícito", False, "'pau mandado', 'negra comunista': misoginia, racismo e política"),
    "17672418": (EST, "sutil", False, "Ironia sobre submissão ('obedecendo o chefe')"),
    "18141533": (DESQ, "sutil", False, "Deboche ('o choro é livre, mulher') e insinuação sobre vazamento"),
    "18959404": (EST, "sutil", False, "Discurso antifeminista argumentativo, sem insulto"),
    "19313360": (OUTRO, "sutil", True, "Dirigido a um homem; menção à esposa sem desqualificação clara"),
    "19329517": (DESQ, "explícito", False, "'gorda escrota': ataque à aparência"),
    "19372325": (VIOL, "explícito", False, "Endossa violência contra a mulher ('rajadão merecido')"),
    "19383969": (DESQ, "sutil", True, "Desqualifica a 'narrativa tristinha' de uma mulher; texto confuso, alvo incerto"),
    "19389571": (DESQ, "sutil", False, "Ataque a uma mulher pública pela aparência ('loura', 'deslumbrada')"),
    "19481709": (SEX, "explícito", False, "Lista de insultos com 'cachorra imunda', 'safada' (também homofóbica)"),
    "26a88e48": (SEX, "sutil", False, "Moralismo sexual sobre 'mulher casada'"),
    "278317a9": (SEX, "explícito", False, "Fantasia sexual explícita sobre uma cantora"),
    "2a6efcc4": (DESQ, "sutil", True, "'lacradora hipócrita'; o texto também critica homens que desrespeitam mulheres"),
    "36a30f2c": (EST, "sutil", False, "'doido igual a mulher': estereótipo de irracionalidade"),
    "3de2d529": (EST, "sutil", False, "Aforismo com 'frágil', 'fraca', 'fresca'; parece elogio"),
    "4241437d": (SEX, "explícito", False, "'vagaba' e defesa do acusado de estupro"),
    "4316e034": (EST, "sutil", False, "Generalização: 'mulher é bicho muito estranho'"),
    "5466fe96": (EST, "sutil", False, "Culpabiliza a mulher ('carente', 'culpada') e isenta o homem"),
    "652cdcec": (SEX, "explícito", False, "'piranha briga por homem dos outros' numa lista de estereótipos"),
    "687e258f": (SEX, "sutil", False, "Cita a mãe criticando a roupa ('piriguete') em tom de humor"),
    "6eb00cbd": (OUTRO, "sutil", True, "'meter o pau' no sentido de criticar; misoginia não evidente"),
    "6f339b17": (EST, "sutil", True, "Pode estar denunciando o estereótipo da 'doida', e não reproduzindo"),
    "70d69ce7": (OUTRO, "sutil", False, "Espanhol; 'feminazi' entre outros grupos"),
    "7f261342": (DESQ, "explícito", False, "'mulher ridícula em todos os sentidos'"),
    "89f7c340": (SEX, "explícito", False, "'putas se maquiando e tentando ser gostosas'"),
    "8ca840bc": (DESQ, "explícito", False, "Ironiza a 'solidão da mulher negra' e chama de 'traste'; misoginia e racismo"),
    "afff74d3": (SEX, "explícito", False, "'filha da puta', 'depósito de porra'; discurso de fórum masculinista"),
    "ba49668b": (OUTRO, "sutil", True, "Sátira listando ofensas de terceiros ('só tem puta', 'mocreias')"),
    "cb9ee413": (EST, "sutil", False, "'mulherzinha' como insulto a um homem"),
    "d184c60e": (DESQ, "sutil", False, "'mulher completamente descontrolada'"),
    "d4316bba": (SEX, "explícito", True, "Autorreferente ('viciado', masculino); alvo feminino incerto"),
    "d6541c3b": (DESQ, "sutil", False, "'mulher nessa idade falando besteira'"),
    "f55ef362": (VIOL, "sutil", False, "Intimidação ('dava dois gritos no ouvido dela, ela entra no eixo')"),
}


def build_manual_coding() -> pd.DataFrame:
    """Uma linha por texto errado, com a codificação por leitura e os modelos que erraram."""
    errors = pd.read_csv(PHASE5_ERROR_ANALYSIS_FILE, dtype={"id": str})
    per_text = (
        errors.groupby("id")
        .agg(
            y_true=("y_true", "first"),
            source=("source", "first"),
            confidence_label=("confidence_label", "first"),
            models_wrong=("model_key", lambda s: ",".join(sorted(s))),
            n_models_wrong=("model_key", "nunique"),
            keyword_category=("dissertation_category", lambda s: " | ".join(sorted(set(s)))),
        )
        .reset_index()
    )
    per_text["key"] = per_text["id"].str[:8]
    missing = sorted(set(per_text["key"]) - set(_CODES))
    if missing:
        raise KeyError(f"Textos sem codificação manual: {missing}. Atualize _CODES em src/error_coding.py.")
    codes = pd.DataFrame.from_dict(
        _CODES, orient="index", columns=["category", "style", "label_questionable", "note"]
    ).rename_axis("key").reset_index()
    out = per_text.merge(codes, on="key", how="left").drop(columns="key")
    out.insert(1, "error_kind", out["y_true"].map({1: "FN", 0: "FP"}))
    out["coded_by"] = CODER
    out["human_review"] = _existing_human_review(out["id"])
    return out.sort_values(["error_kind", "category", "id"]).reset_index(drop=True)


def _existing_human_review(ids: pd.Series) -> pd.Series:
    """Relê a revisão humana já gravada, para que regerar o arquivo não a apague."""
    if not PHASE5_ERROR_CODING_FILE.exists():
        return pd.Series("", index=ids.index)
    prev = pd.read_csv(PHASE5_ERROR_CODING_FILE, dtype=str, keep_default_na=False)
    if "human_review" not in prev:
        return pd.Series("", index=ids.index)
    return ids.map(prev.set_index("id")["human_review"]).fillna("")


def summarize_manual_coding(coding: pd.DataFrame) -> pd.DataFrame:
    """Contagens por modelo, tipo de erro, categoria e estilo (cada modelo conta os textos que errou)."""
    errors = pd.read_csv(PHASE5_ERROR_ANALYSIS_FILE, dtype={"id": str})
    merged = errors[["model", "id", "error_type"]].merge(
        coding[["id", "error_kind", "category", "style", "label_questionable"]], on="id"
    )
    merged["error_kind"] = merged["error_kind"].where(
        ~merged["error_type"].str.startswith("Resposta inválida"), "Inválida"
    )
    return (
        merged.groupby(["model", "error_kind", "category", "style"], as_index=False)
        .agg(n_errors=("id", "count"), n_label_questionable=("label_questionable", "sum"))
        .sort_values(["model", "error_kind", "n_errors"], ascending=[True, True, False])
        .reset_index(drop=True)
    )


def save_manual_coding() -> tuple[pd.DataFrame, pd.DataFrame]:
    coding = build_manual_coding()
    summary = summarize_manual_coding(coding)
    coding.to_csv(PHASE5_ERROR_CODING_FILE, index=False, encoding="utf-8")
    summary.to_csv(PHASE5_ERROR_CODING_SUMMARY_FILE, index=False, encoding="utf-8")
    return coding, summary


if __name__ == "__main__":
    coding, summary = save_manual_coding()
    print(coding.groupby(["error_kind", "category"]).size().to_string())
    print(f"\nRótulos questionáveis: {int(coding['label_questionable'].sum())} de {len(coding)} textos")
    print(summary.to_string(index=False))
