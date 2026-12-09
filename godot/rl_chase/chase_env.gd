extends Node3D

const CATCH_DISTANCE := 2.0

@export var env_index := 0
## Physics frames (60 per second of game time) the runner has to survive.
@export var max_episode_steps := 900

@onready var static_surfaces: LibSM64StaticSurfacesHandler = $LibSM64StaticSurfacesHandler
@onready var chaser_mario: ChaseMario = $ChaserMario
@onready var chaser_agent: ChaseAgent = $ChaserAgent
@onready var runner_mario: ChaseMario = $RunnerMario
@onready var runner_agent: ChaseAgent = $RunnerAgent

var _episode_steps := 0

func _ready() -> void:
	pass

func init_sm64() -> void:
	chaser_mario.create()
	chaser_mario.apply_tint()

	runner_mario.create()
	runner_mario.apply_tint()

	# Use the current scene node positions to keep spawns aligned with the arena.
	chaser_agent.start_pos = chaser_mario.global_position
	runner_agent.start_pos = runner_mario.global_position

	# This node ends the episode for both agents: their own limit must never fire first.
	chaser_agent.reset_after = max_episode_steps * 2
	runner_agent.reset_after = max_episode_steps * 2

func _physics_process(_delta: float) -> void:
	if chaser_mario.id < 0 or runner_mario.id < 0:
		return

	if chaser_agent.needs_reset or runner_agent.needs_reset:
		# Requested by the trainer or the HUD.
		chaser_agent.discard_episode()
		runner_agent.discard_episode()
		_reset_both()
		return

	_episode_steps += 1
	var ended := _episode_steps >= max_episode_steps

	var chaser_attacks := chaser_mario.rl_button_b or chaser_mario.rl_button_z
	if chaser_attacks and chaser_mario.global_position.distance_to(runner_mario.global_position) < CATCH_DISTANCE:
		chaser_agent.reward += 10.0
		runner_agent.reward -= 10.0
		ended = true
	elif runner_mario.global_position.y < MarioAgent.FALL_HEIGHT:
		# Falling loses the chase too. Otherwise jumping off the arena would be the
		# runner's way out of being caught.
		runner_agent.reward -= 10.0

	for agent in [chaser_agent, runner_agent]:
		if agent.mario.global_position.y < MarioAgent.FALL_HEIGHT:
			ended = true

	if ended:
		chaser_agent.done = true
		runner_agent.done = true
		_reset_both()

func _reset_both() -> void:
	_episode_steps = 0
	chaser_agent.reset()
	runner_agent.reset()
