# mario64-RL-godot

Super Mario 64 com Reinforcement Learning na Godot.

> Esta é a pasta `godot/` do repositório [mario64-RL](../README.md). Os caminhos
> e comandos deste documento partem dela.

Projeto que coloca o Mario do **Super Mario 64** (via emulação da engine original
dentro da Godot) para aprender tarefas com **Reinforcement Learning**: parkour até
um alvo, perseguição/fuga e batalhas multi-agente em times. Inclui três ambientes
de treino, scripts de treinamento com **Stable-Baselines3 (PPO)** e **RLlib
(MAPPO com crítico centralizado)** e exportação de políticas em **ONNX**
(rodá-las dentro da Godot tem requisitos extras, ver §8).

> **Créditos ao projeto original:** a base deste repositório — o addon
> `libsm64_godot`, a GDExtension, as cenas demo e o manual — é o trabalho
> **[libsm64-godot](https://github.com/Brawmario/libsm64-godot)** de
> **Brawmario**, que por sua vez usa a **[libsm64](https://github.com/libsm64/libsm64)**
> (engine do SM64 como biblioteca). A camada de RL (`rl_parkour`, `rl_chase`,
> `rl_brawl`, `rl_common`, integração com Godot RL Agents / SB3 / RLlib) foi
> desenvolvida sobre essa base neste repositório. Todo o mérito pela integração
> SM64 ↔ Godot pertence aos autores originais; veja a seção [Créditos](#créditos).

---

## Índice

1. [Requisitos](#1-requisitos)
2. [Estrutura do projeto](#2-estrutura-do-projeto)
3. [Começando (Godot)](#3-começando-godot)
4. [O addon libsm64_godot (resumo)](#4-o-addon-libsm64_godot-resumo)
5. [Ambientes de RL](#5-ambientes-de-rl)
6. [Treinamento com Stable-Baselines3 (single-agent)](#6-treinamento-com-stable-baselines3-single-agent)
7. [Treinamento multi-agente com RLlib / MAPPO (brawl)](#7-treinamento-multi-agente-com-rllib--mappo-brawl)
8. [Inferência (usar um modelo treinado)](#8-inferência-usar-um-modelo-treinado)
9. [Export, Docker e CI](#9-export-docker-e-ci)
10. [Notas técnicas de arquitetura](#10-notas-técnicas-de-arquitetura)
11. [Solução de problemas](#11-solução-de-problemas)
12. [Créditos](#créditos)

---

## 1. Requisitos

| Componente | Versão / detalhe |
|---|---|
| Godot Engine | **4.5.2** (projeto usa `config/features=4.5`) |
| GDExtension compilada | em `addons/libsm64_godot/extension/bin`; **os binários não são versionados**: copie de uma build do projeto original ou compile (§9) |
| Python (treino) | **3.11**, em um venv criado por você (ver abaixo) |
| ROM Super Mario 64 (USA) | SHA-256 `17ce0773…bb21d91` (ver abaixo; **não acompanha o repo**) |
| GPU | opcional (PyTorch usa CUDA se disponível; CPU funciona) |

### ROM do Super Mario 64 (USA)

Por motivos legais, a ROM **não** é distribuída aqui (o arquivo `baserom.us.z64`
é ignorado pelo git). Para rodar qualquer cena você precisa de uma ROM USA do
SM64 cujo SHA-256 seja exatamente:

```
17ce077343c6133f8c9f2d6d6d9a4ab62c8cd2aa57c40aea1f490b4c8bb21d91
```

Coloque o arquivo como `baserom.us.z64` na **raiz do projeto** — as três cenas
de treino procuram primeiro `res://baserom.us.z64` e depois `baserom.us.z64`
(ver `rl_parkour/main.gd`, `rl_chase/chase_main.gd`, `rl_brawl/brawl_main.gd`).
A verificação do hash é feita por `LibSM64Global.load_rom_file()`.

### Dependências Python

São duas pilhas, cada uma no seu venv:

| Arquivo | Para quê |
|---|---|
| `requirements.txt` | treino com Stable-Baselines3 (§6) |
| `requirements.rllib.txt` | MAPPO com RLlib (§7); inclui o anterior e fixa o Ray 2.48.0 |

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

No Linux/macOS: `python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt`.

Os pins partem do `godot-rl==0.8.2`, que exige `stable-baselines3<=2.4.0` e
`gymnasium<=1.0.0`; os comentários dos arquivos explicam os demais.

Existe ainda o `requirements.mappo.txt`, um ambiente **legado e isolado**
(Ray 1.8 + MARLlib + `gym==0.20`) que nenhum script atual usa: **não instale
junto** com os outros.

---

## 2. Estrutura do projeto

```
.
├── addons/
│   ├── libsm64_godot/        # addon SM64 (projeto original Brawmario)
│   │   ├── static/           # LibSM64Global (ROM, init/terminate)
│   │   ├── libsm64_mario/    # LibSM64Mario (Node3D do Mario)
│   │   ├── handlers/         # superfícies estáticas e objetos móveis
│   │   ├── components/       # propriedades físicas das superfícies
│   │   └── extension/        # .gdextension (binários em bin/, não versionados)
│   └── godot_rl_agents/      # addon de RL (controllers, sensores, sync, ONNX)
├── extension/                # fontes C++ da GDExtension (SConstruct, src/, doc_classes/)
├── libsm64_godot_demo/       # cenas demo do addon original
├── rl_parkour/               # ambiente 1: correr até o alvo
├── rl_chase/                 # ambiente 2: perseguição (chaser × runner)
├── rl_brawl/                 # ambiente 3: batalha multi-agente em times
├── rl_common/                # treino SB3 (train_sb3.py) e preparo das arenas (rl_arena.gd)
├── docs/                     # manual do addon (manual.md + imagens)
├── export_presets.cfg        # presets Win/Linux/macOS/Web
├── Dockerfile                # export headless via godot-ci:4.5.2
├── requirements*.txt         # dependências Python
├── logs/                     # TensorBoard/checkpoints (local, ignorado no git)
└── models/checkpoints/       # checkpoints de modelos (local, ignorado no git)
```

Cena principal do projeto (Godot): `res://libsm64_godot_demo/main.tscn`.

---

## 3. Começando (Godot)

1. Abra a Godot **4.5.2** e importe a pasta do projeto.
2. Ative o plugin `LibSM64 Godot` em **Projeto → Configurações → Plugins** (se
   aparecer erro de extensão, recarregue o projeto).
3. Coloque a ROM como `baserom.us.z64` na raiz do projeto.
4. Rode a cena demo (`libsm64_godot_demo/main.tscn`) ou uma das cenas de treino:
   - `rl_parkour/main.tscn`
   - `rl_chase/chase_main.tscn`
   - `rl_brawl/brawl_main.tscn`

Sem a ROM, as cenas exibem erro (`ROM not found`) e não inicializam o mundo.

---

## 4. O addon libsm64_godot (resumo)

Documentação completa do addon no original e em [`docs/manual.md`](docs/manual.md).
Resumo dos blocos usados pelos ambientes de RL:

- **`LibSM64Global`** — carrega a ROM (`load_rom_file()` com checagem SHA-256),
  inicializa/encerra o mundo (`init()` / `terminate()`).
- **`LibSM64Mario`** (`extends Node3D`) — o Mario; múltiplas instâncias por cena.
  Os agentes de RL estendem essa classe via `RLMario` (ver §10).
- **`LibSM64StaticSurfacesHandler`** — carrega os meshes do grupo
  `libsm64_static_surfaces` como colisão estática (`load_static_surfaces()`).
- **`LibSM64SurfaceObjectsHandler`** — objetos móveis de colisão.
- **`LibSM64AudioStreamPlayer`** — áudio gerado pela engine do SM64.
- A física do Mario roda a **30 ticks/s** (`LibSM64.tick_delta_time`); use meshes
  **simples e low-poly** para colisão.

---

## 5. Ambientes de RL

Todos os ambientes seguem o protocolo do addon **Godot RL Agents**
(`addons/godot_rl_agents`): cada agente estende `AIController3D` e implementa
`get_obs()`, `get_reward()`, `get_action_space()`, `set_action()` e `reset()`.
Quando um episódio acaba, o agente (parkour) ou o ambiente (chase e brawl) soma
a recompensa final, marca `done` e reposiciona os Marios na hora; o nó `sync`
(porta padrão **11008**) lê `reward` e `done` no passo seguinte.

As cenas `main` instanciam **`num_envs` (padrão 4)** cópias do ambiente lado a
lado. Para acelerar a física, passe `--speedup=N` na linha de comando da Godot
(o `sync` sobrescreve o `time_scale` da cena). Limites de tempo são contados em
**frames de física** (60 por segundo de jogo); com `action_repeat=8`, cada passo
do agente vale 8 frames.

As observações ficam em **[−1, 1]**: posições relativas ÷ 30 m e velocidades
÷ 30 m/s (com corte), ângulo de face ÷ π, id da ação do SM64 ÷ 511, um bit
"no ar" e um sensor de raios (8×4, alcance 10 m, cone de 60°×60°) que acompanha
a posição e a direção do Mario.

> **Modelos treinados antes de 08/12/2026 não servem mais:** a escala e o
> significado das observações mudaram.

Espaço de ação (igual nos três ambientes — 5 canais contínuos):

| Canal | Efeito |
|---|---|
| `stick_x`, `stick_y` | analógico do Mario (−1…1) |
| `button_a` | pulo (> 0 = pressionado) |
| `button_b` | soco/ataque (> 0 = pressionado) |
| `button_z` | agachar/ground-pound (> 0 = pressionado) |

Implementação em `rl_parkour/mario_agent.gd` (`set_action()` → `RLMario.rl_*`).

### 5.1 `rl_parkour` — correr até o alvo

- **Cena:** `rl_parkour/main.tscn` (ambiente `parkour_env.tscn`).
- **Agente:** `MarioAgent` (`mario_agent.gd`) + `RLMario` (`rl_mario.gd`).
- **Observação (41 valores):** posição relativa do alvo (3) + velocidade (3) +
  face (1) + id da ação (1) + no ar (1) + raios (32).
- **Recompensa:** `-0.01 × distância` por passo; **+10** ao chegar (< 2 m);
  **−10** ao cair (`y < −10`). No passo em que o episódio acaba entra só a
  recompensa final.
- **Fim de episódio:** chegou, caiu ou 1000 frames (~17 s).

### 5.2 `rl_chase` — perseguição

- **Cena:** `rl_chase/chase_main.tscn` (ambiente `chase_env.tscn`).
- **Agente:** `ChaseAgent` (`chase_agent.gd`, estende `MarioAgent`), com
  `is_chaser` (papel) e referência ao `enemy`.
- **Observação (42 valores):** posição relativa do inimigo (3) + os mesmos 6
  valores de estado do parkour + **flag de papel** (1 = perseguidor,
  0 = fugitivo) + raios (32).
- **Recompensa:** perseguidor `-0.01 × distância` e **+10** ao pegar (< 2 m
  apertando B/Z); fugitivo `+0.01 × distância` e **−10** ao ser pego; **−10**
  para quem cair.
- **Fim de episódio:** captura, queda de um dos dois ou 900 frames (15 s),
  sempre para os dois agentes ao mesmo tempo.

### 5.3 `rl_brawl` — batalha em times (multi-agente)

- **Cenas:** `rl_brawl/brawl_main.tscn` (ambiente `brawl_env.tscn`).
- **Times:** configuráveis no editor via array de `TeamConfig`
  (`team_name`, `team_color`, `team_texture`, `team_size`) — ver
  [`rl_brawl/README.md`](rl_brawl/README.md).
- **Agente:** `BrawlAgent` (estende `MarioAgent`); Mario com
  `apply_team_appearance()` (overlay da cor do time).
- **Observação local (64 valores):** velocidade (3) + face (1) + id da ação (1)
  + no ar (1) + vida/8 (1) + time (1) + até 4 inimigos (posição relativa +
  vida, 16) + até 2 aliados (8) + raios (32). Slots vazios = zero.
- **Estado global (9 por agente, p/ o crítico centralizado):** posição relativa
  ao centro da arena (3) + velocidade (3) + vida/8 + vivo + time. Agentes
  mortos zeram tudo menos o time.
- **Recompensa:** `+1 × dano causado`, `+5 × abates`, `−1 × dano sofrido`,
  `−5 × mortes` (pesos ajustáveis: `damage_reward`, `kill_reward`,
  `damage_taken_penalty`, `death_penalty`, `survival_reward`). Cair da arena
  conta como morte.
- **Combate** (`brawl_env.gd`): ataque com B/Z dentro de `attack_range` e após
  `attack_cooldown`; `damage_wedges` (1 por padrão) por golpe. A partida vai até
  `max_episode_steps` (frames) ou restar ≤ 1 time vivo, e o `done` vale para
  todos os agentes da arena ao mesmo tempo (quem morreu espera o fim). Defaults
  no script: 2.0 m / 0.5 s / 900 frames, mas a cena de treino `brawl_main.tscn`
  define **1.0 m / 1.0 s / 1000 frames, com 2 times de 3 Marios**.
- **Políticas:** uma por time (`team_0`, `team_1`, …) — ver §7 e
  [`rl_brawl/README.rllib.md`](rl_brawl/README.rllib.md).

---

## 6. Treinamento com Stable-Baselines3 (single-agent)

Um único script compartilhado atende os três ambientes:

```
rl_common/train_sb3.py            # implementação
rl_parkour/train.py               # wrappers finos (compatibilidade)
rl_chase/train.py
rl_brawl/train.py                 # (single-agent; p/ multi-agente ver §7)
```

Uso (também vale `python -m rl_common.train_sb3 ...`):

```bash
# Treino no editor (Godot aberto na cena de treino)
python rl_parkour/train.py --timesteps 1000000 --experiment_dir logs/parkour --experiment_name run1

# Treino com binário exportado, 4 envs em paralelo, física 8x
python rl_parkour/train.py --env_path export/linux64/libsm64-godot-demo.x86_64 \
  --n_parallel 4 --speedup 8 --timesteps 1000000 \
  --experiment_dir logs/parkour --experiment_name run1 \
  --save_model_path models/parkour_run1 --onnx_export_path models/parkour_run1.onnx
```

Principais flags: `--env_path` (binário; omita p/ treinar no editor), `--viz`
(mostra a simulação), `--n_parallel`, `--speedup`, `--seed`,
`--resume_model_path` (continuar/inferir), `--save_model_path`,
`--save_checkpoint_frequency`, `--onnx_export_path`, `--inference`,
`--linear_lr_schedule`, `--timesteps`.

Hiperparâmetros padrão (PPO, `MultiInputPolicy`): `lr=0.0003`, `n_steps=32`,
`ent_coef=0.0001`, logs TensorBoard no `--experiment_dir`:

```bash
tensorboard --logdir logs
```

> **SB3 × Ray:** se o pacote `ray` estiver instalado no mesmo venv, o script
> avisa que SB3 e `ray[rllib]` são incompatíveis entre si (são stacks
> alternativas: §6 **ou** §7).

---

## 7. Treinamento multi-agente com RLlib / MAPPO (brawl)

Arquivos: `rl_brawl/train_rllib_mappo.py`, `rl_brawl/rllib_config.yaml`,
`rl_brawl/rllib_models.py` (detalhes em
[`rl_brawl/README.rllib.md`](rl_brawl/README.rllib.md)).

Use um venv próprio com `requirements.rllib.txt`.

```bash
# 1. Abra a Godot e dê PLAY na cena rl_brawl/brawl_main.tscn
# 2. No terminal:
python rl_brawl/train_rllib_mappo.py --config_file rl_brawl/rllib_config.yaml --experiment_dir logs/rllib
```

Como funciona:

- Cada time vira uma política RLlib (`team_0`, `team_1`, …); o mapeamento
  agente→política segue a ordem de spawn (`_spawn_teams()`), replicada por
  ambiente — os argumentos `--num_teams`, `--team_size` e `--num_envs`
  **precisam coincidir com a cena** (defaults 2/3/4, iguais aos da
  `brawl_main.tscn`).
- O algoritmo é **MAPPO**: o ator usa a observação local e um **crítico
  centralizado** (`CentralCriticModel`) consome o estado global do ambiente.
- Config padrão (`rllib_config.yaml`): PPO/Torch, rede `[256, 256]` ReLU,
  `lr=0.0003`, `train_batch_size=4000`, `sgd_minibatch_size=128`,
  `num_sgd_iter=10`, `clip_param=0.2`, filtro `MeanStdFilter`, 1M timesteps.
- Com `num_env_runners=0`, o worker local conecta na porta **11008** (Godot
  aberto no editor). Ao final, as políticas são exportadas em **ONNX** para a
  pasta do experimento (com as limitações descritas em §8); as métricas ficam lá
  também (`result.json`, `progress.csv` e eventos do TensorBoard).
- Para o RLlib a instância inteira da Godot é um único episódio: os agentes de
  uma arena que terminou antes ficam parados até as outras terminarem.
- Os temporários do Ray vão para a pasta padrão dele (`--ray_temp_dir` muda).

---

## 8. Inferência (usar um modelo treinado)

- **SB3:** `python rl_parkour/train.py --resume_model_path <modelo.zip> --inference --timesteps <n>`
  (exige a cena/binário rodando da mesma forma que no treino).
- **ONNX na Godot:** exporte com `--onnx_export_path` (SB3). O addon traz o wrapper
  (`addons/godot_rl_agents/onnx/`), mas ele é em **C#**: exige a Godot **.NET**,
  uma solução C# no projeto (o repositório não tem `.csproj`) e o pacote NuGet
  `Microsoft.ML.OnnxRuntime`. Depois, no nó do agente (parkour e chase), mude
  **Control Mode** para *ONNX Inference* e preencha **Onnx Model Path**. Esse
  caminho ainda não foi verificado neste repositório.
- **ONNX do RLlib (brawl):** é o do exportador do próprio RLlib e **não está
  pronto para uso**: recebe `obs` + `state` concatenados (118 valores), devolve
  médias e log-desvios (10), só roda com lote de 32 e não inclui o
  `MeanStdFilter` aplicado no treino.

---

## 9. Export, Docker e CI

Presets (`export_presets.cfg`): **Windows Desktop** (`export/win64/*.exe`),
**Linux/X11** (`export/linux64/*.x86_64`), **macOS** (`export/macos/*.zip`) e
**Web**. O treino com binário usa o export Linux.

```bash
# Export headless via Docker (imagem Godot 4.5.2)
docker build -t mario64-rl-godot .
docker run -it mario64-rl-godot
```

O **CI** (`.github/`, na raiz do repositório) compila a GDExtension
(Windows/Linux/macOS/Web), exporta a demo e publica os artefatos.

`extension/godot-cpp` e `extension/libsm64` são submódulos, nos mesmos commits
que a versão 2.7.2 do projeto original usa. Para compilar manualmente:

1. Baixe os submódulos:

   ```bash
   git submodule update --init
   ```

2. Compile a [libsm64](https://github.com/libsm64/libsm64) e copie (sem mover)
   a biblioteca de `extension/libsm64/dist/` para
   `addons/libsm64_godot/extension/bin`.
3. Na pasta `extension`, rode `scons target=template_debug use_mingw=yes`
   (debug) ou `scons target=template_release use_mingw=yes` (release).

---

## 10. Notas técnicas de arquitetura

- **Reset do Mario:** `RLMario.respawn()` destrói e recria o Mario, porque
  teleportar manteria a ação, a vida e a velocidade do episódio anterior.
  Exceção: um Mario que ainda não deu nenhum tick é só teleportado, porque
  apagá-lo derruba a libsm64.
- **Entradas:** `RLMario` sobrescreve `_make_mario_inputs()` para ler
  `rl_stick` e `rl_button_*` em vez do teclado.
- **Sem interpolação:** `RLMario` desliga `interpolate` e copia o estado a cada
  frame de física, para observações e fim de episódio lerem a simulação e não
  o render.
- **Superfícies:** as cenas `main` posicionam todas as arenas e só então chamam
  `load_static_surfaces()`, uma única vez (cada chamada substitui a anterior).
- **Colisão dos raios e piso de queda:** `rl_common/rl_arena.gd` cria um corpo
  de colisão para cada malha (o `RayCast3D` não enxerga malhas) e um piso
  invisível em `y = −15`. Sem ele a libsm64 trata o vazio como parede e o Mario
  não consegue cair.
- **Brawl:** os agentes são criados em código, então o `sync` só é criado depois
  que eles existem.

---

## 11. Solução de problemas

| Sintoma | O que fazer |
|---|---|
| `ROM not found` | coloque `baserom.us.z64` na raiz do projeto |
| Classes `LibSM64...` não declaradas | a extensão não está em `addons/libsm64_godot/extension/bin` (§9) |
| `Couldn't connect to Python server` | suba o script de treino e dê PLAY de novo |
| Porta 11008 ocupada | encerre o treino anterior |
| `pyarrow requires NumPy 2.0 or newer` | instale pelo `requirements.rllib.txt`, que fixa o `pyarrow` |
| `FileNotFoundError` com caminho enorme no Ray (Windows) | não use `--ray_temp_dir` dentro do projeto; o limite é de 260 caracteres |

---

## Créditos

- **[libsm64-godot](https://github.com/Brawmario/libsm64-godot)** (Brawmario):
  addon, GDExtension, cenas demo e manual. Licença MIT,
  © 2022 Renato Rotenberg (ver [`LICENSE`](LICENSE)).
- **[libsm64](https://github.com/libsm64/libsm64)**: a engine do Mario como
  biblioteca.
- **[Godot RL Agents](https://github.com/edbeeching/godot_rl_agents)** (Edward
  Beeching): `addons/godot_rl_agents` e o pacote `godot-rl`.
- **Super Mario 64** é propriedade da Nintendo. Este repositório não distribui
  a ROM.
