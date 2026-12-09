"""Verificações de possíveis vieses do prompt (pedidas pela banca).

1. Cópia do exemplo do prompt do IPA: o prompt do IPA usado a partir do
   Experimento A traz como exemplo as respostas "Entre 26% e 50%" (Q2, letra b)
   e "No máximo 5 anos" (Q3, letra b). Mede, em cada conjunto de dados, a
   proporção de agentes que escolheram essas alternativas.
2. R² da regressão OLS com o escore Q2-Q8 e com o escore Q4-Q8 (sem as duas
   perguntas do exemplo), no estudo piloto e no Experimento A.
3. Checagem de manipulação do Experimento A sem os itens do BFI-44 que repetem
   palavras das descrições usadas para induzir a personalidade.

Rodar a partir da raiz do repositório:
    python src/analise/analise_vies_prompt.py
Saída: resultados/vies_prompt.json
"""
import csv
import glob
import json
import os

import numpy as np
from scipy.stats import spearmanr

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRACOS = ["Extroversão", "Afabilidade", "Consciência", "Neuroticismo", "Abertura à Experiência"]
PONTOS = {"a": 4, "b": 3, "c": 2, "d": 1}
PONTOS_Q2 = {"a": 1, "b": 2, "c": 3, "d": 4}

# Itens do BFI-44 que repetem palavras das descrições de indução do mesmo traço
# (questionarios/perfis_personalidade.json):
ITENS_SOBREPOSTOS = {
    "Extroversão": [6, 36],          # reservada; extrovertida e sociável
    "Afabilidade": [2, 22],          # criticar; confia
    "Consciência": [18, 23, 28],     # desorganizada; preguiçosa; concluir as tarefas
    "Neuroticismo": [9, 24, 39],     # estresse; emocional; nervosa
    "Abertura à Experiência": [5, 20, 30, 41],  # ideias novas; imaginação fértil; artísticos
}


def ler(caminho):
    with open(caminho, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def respostas_ipa(linha):
    r = (linha.get("ipa_respostas") or "").split(",")
    return r if len(r) == 8 else None


def r2_ols(X, y):
    X1 = np.column_stack([np.ones(len(y)), X])
    b, *_ = np.linalg.lstsq(X1, y, rcond=None)
    e = y - X1 @ b
    return float(1 - e.var() / y.var())


def main():
    saida = {"copia_exemplo_ipa": {}, "r2_q2q8_vs_q4q8": {}, "manipulacao_sem_itens_sobrepostos": {}}

    # 1. Cópia do exemplo
    for caminho in sorted(glob.glob(os.path.join(BASE, "resultados", "**", "*.csv"), recursive=True)):
        if "descartado" in caminho:
            continue
        linhas = ler(caminho)
        if not linhas or "ipa_respostas" not in linhas[0]:
            continue
        resp = [r for r in (respostas_ipa(x) for x in linhas) if r]
        if len(resp) < 30:
            continue
        n = len(resp)
        q2b = sum(r[1] == "b" for r in resp)
        q3b = sum(r[2] == "b" for r in resp)
        ambas = sum(r[1] == "b" and r[2] == "b" for r in resp)
        nome = os.path.relpath(caminho, BASE).replace("\\", "/")
        saida["copia_exemplo_ipa"][nome] = {
            "n": n,
            "q2_b_pct": round(100 * q2b / n, 1),
            "q3_b_pct": round(100 * q3b / n, 1),
            "ambas_pct": round(100 * ambas / n, 1),
        }

    # 2. R² com Q2-Q8 e com Q4-Q8
    for rotulo, rel in [("piloto", "resultados/piloto/dataset_llama31_8b.csv"),
                        ("experimento_a", "resultados/principal/exp_a_bfi44_multitraco_8b.csv")]:
        linhas = [x for x in ler(os.path.join(BASE, rel)) if respostas_ipa(x)]
        X = np.array([[float(x[f"nivel_{t}_num"]) for t in TRACOS] for x in linhas])
        R = [respostas_ipa(x) for x in linhas]
        q2q3 = np.array([PONTOS_Q2[r[1]] + PONTOS[r[2]] for r in R], dtype=float)
        q4q8 = np.array([sum(PONTOS[c] for c in r[3:8]) for r in R], dtype=float)
        saida["r2_q2q8_vs_q4q8"][rotulo] = {
            "n": len(linhas),
            "r2_q2q8": round(r2_ols(X, q2q3 + q4q8), 3),
            "r2_q4q8": round(r2_ols(X, q4q8), 3),
            "r2_q2q3": round(r2_ols(X, q2q3), 3),
            "dp_q2q3": round(float(q2q3.std(ddof=1)), 2),
        }

    # 3. Manipulação sem os itens sobrepostos (Experimento A, BFI-44)
    with open(os.path.join(BASE, "questionarios", "bfi44.json"), encoding="utf-8") as f:
        itens = json.load(f)["itens"]
    linhas = ler(os.path.join(BASE, "resultados", "principal", "exp_a_bfi44_multitraco_8b.csv"))
    for t in TRACOS:
        ids = [i for i in itens if i["dimensao"] == t]
        restantes = [i for i in ids if i["id"] not in ITENS_SOBREPOSTOS[t]]
        niveis, completo, reduzido = [], [], []
        for x in linhas:
            raw = (x.get("bfi_raw") or "").split(",")
            if len(raw) != 44:
                continue
            notas = {i + 1: int(v) for i, v in enumerate(raw)}
            aj = lambda it: 6 - notas[it["id"]] if it["reverso"] else notas[it["id"]]
            niveis.append(float(x[f"nivel_{t}_num"]))
            completo.append(np.mean([aj(i) for i in ids]))
            reduzido.append(np.mean([aj(i) for i in restantes]))
        rc, _ = spearmanr(niveis, completo)
        rr, pr = spearmanr(niveis, reduzido)
        saida["manipulacao_sem_itens_sobrepostos"][t] = {
            "n": len(niveis),
            "itens_total": len(ids),
            "itens_excluidos": ITENS_SOBREPOSTOS[t],
            "rho_todos_os_itens": round(float(rc), 3),
            "rho_sem_itens_sobrepostos": round(float(rr), 3),
            "p_sem_itens_sobrepostos": float(pr),
        }

    destino = os.path.join(BASE, "resultados", "vies_prompt.json")
    with open(destino, "w", encoding="utf-8") as f:
        json.dump(saida, f, ensure_ascii=False, indent=2)
    print(json.dumps(saida, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
