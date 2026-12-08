# mario64-RL

Reinforcement Learning com o Mario do **Super Mario 64** em duas engines. Os dois
projetos usam a [libsm64](https://github.com/libsm64/libsm64) e são
independentes: cada um tem código, dependências e documentação próprios.

| Pasta | Engine | Ambientes | Treino | Documentação |
|---|---|---|---|---|
| [`godot/`](godot) | Godot 4.5.2 | parkour, perseguição, batalha em times | Stable-Baselines3 (PPO) e RLlib (MAPPO) | [`godot/README.md`](godot/README.md) |
| [`unity/`](unity) | Unity 2022.3.62f3 | parkour, parkour competitivo, Dreamer, perseguição, batalha em times | ML-Agents, Stable-Baselines3 e um Dreamer simplificado | [`unity/README.md`](unity/README.md) |

Os comandos de cada documentação partem da pasta do respectivo projeto.

## Como baixar

```bash
git clone https://github.com/PedroM2626/mario64-RL.git
```

O clone tem pouco mais de 300 MB, em boa parte resultados de treino do projeto
Unity que estão no histórico.

Só o projeto Godot usa submódulos, necessários apenas para compilar a extensão
(ver [`godot/README.md`](godot/README.md#9-export-docker-e-ci)):

```bash
git submodule update --init
```

## ROM

Os dois projetos precisam da ROM americana do Super Mario 64, que **não**
acompanha o repositório. É o mesmo arquivo para ambos (SHA-256
`17ce077343c6133f8c9f2d6d6d9a4ab62c8cd2aa57c40aea1f490b4c8bb21d91`). Coloque uma
cópia chamada `baserom.us.z64` em `godot/` e outra em `unity/`.

## Python

Use um ambiente virtual para cada projeto, porque as dependências são diferentes:
Python 3.11 no Godot e 3.9 (ou 3.8) no Unity.

## Histórico

Este repositório junta `mario64-RL-godot` (em `godot/`) e `mario64-RL-unity` (em
`unity/`) com `git subtree`, sem squash: os commits dos dois estão aqui.

Nos commits anteriores à junção os caminhos não têm o prefixo da pasta, então
`git log -- godot/arquivo` não os mostra. Para ver esse histórico, parta do último
commit de cada projeto e use o caminho antigo:

```bash
git log 5c86268 -- rl_parkour/mario_agent.gd             # Godot
git log 25d855b -- Assets/ParkourRL/Scripts/MarioRLAgent.cs   # Unity
```

## Créditos e licenças

- **Godot:** construído sobre o
  [libsm64-godot](https://github.com/Brawmario/libsm64-godot), de Brawmario.
  Licença em [`godot/LICENSE`](godot/LICENSE).
- **Unity:** usa o [libsm64-unity](https://github.com/libsm64/libsm64-unity).
  Licença em [`unity/LICENSE`](unity/LICENSE).
