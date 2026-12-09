extends MarioAgent
class_name BrawlAgent

@export var team_id := 0
@export var max_enemies_observed := 4
@export var max_allies_observed := 2
@export var damage_reward := 1.0
@export var kill_reward := 5.0
@export var damage_taken_penalty := 1.0
@export var death_penalty := 5.0
@export var survival_reward := 0.0
## Reward per meter of getting closer to the nearest enemy. A new policy almost never
## lands a hit by chance, so it needs to be led to the others.
@export var approach_reward := 0.1
@export var attack_range := 2.0
@export var attack_cooldown := 0.5

var brawl_env: Node
var is_dead := false
var attack_timer := 0.0
var _approached: BrawlAgent

func _ready() -> void:
	super._ready()

func _physics_process(delta: float) -> void:
	super._physics_process(delta)
	if attack_timer > 0.0:
		attack_timer = max(0.0, attack_timer - delta)

func can_attack() -> bool:
	return attack_timer <= 0.0

func register_attack() -> void:
	attack_timer = attack_cooldown

# Combat rewards go straight into `reward`, so the reset at the end of a match
# cannot erase them before sync.gd reads them.
func register_damage_dealt(amount: int) -> void:
	reward += amount * damage_reward

func register_damage_taken(amount: int) -> void:
	reward -= amount * damage_taken_penalty

func register_kill() -> void:
	reward += kill_reward

## `done` is not set here: BrawlEnv sets it for every agent when the match ends.
func register_death() -> void:
	is_dead = true
	reward -= death_penalty

func get_obs() -> Dictionary:
	if not mario or not brawl_env:
		return {"obs": _empty_obs(), "state": _empty_global_state()}

	var obs := _motion_obs()
	var team_count = brawl_env.get_team_count()
	obs.append(float(mario.health_wedges) / 8.0)
	obs.append(float(team_id) / float(max(1, team_count - 1)))

	var enemies = brawl_env.get_enemies_for(self)
	_append_agent_slots(obs, enemies, max_enemies_observed)

	var allies = brawl_env.get_allies_for(self)
	_append_agent_slots(obs, allies, max_allies_observed)

	obs.append_array(_ray_obs())
	var global_state = brawl_env.get_global_state()
	return {"obs": obs, "state": global_state}

func get_obs_space() -> Dictionary:
	var obs = get_obs()
	return {
		"obs": {"size": [len(obs["obs"])], "space": "box"},
		"state": {"size": [len(obs["state"])], "space": "box"},
	}

func _shaping_reward() -> float:
	if is_dead or not mario or not brawl_env:
		return 0.0
	var enemy: BrawlAgent = brawl_env.find_nearest_enemy(self)
	if enemy != _approached:
		# The distance to another enemy cannot be compared with the last one.
		_approached = enemy
		_previous_distance = -1.0
	if not enemy:
		return survival_reward
	return survival_reward + _progress_to(enemy.mario.global_position) * approach_reward / PROGRESS_REWARD

## The match is shared by every agent, so BrawlEnv ends it.
func _episode_tick() -> void:
	pass

func reset() -> void:
	super.reset()
	is_dead = false
	attack_timer = 0.0
	_approached = null

func _append_agent_slots(obs: Array, agents: Array, max_count: int) -> void:
	agents.sort_custom(Callable(self, "_sort_by_distance"))
	for i in range(max_count):
		if i < agents.size() and agents[i].mario:
			var other = agents[i]
			obs.append_array(scaled_vector(other.mario.global_position - mario.global_position, POSITION_SCALE))
			obs.append(float(other.mario.health_wedges) / 8.0)
		else:
			obs.append(0.0)
			obs.append(0.0)
			obs.append(0.0)
			obs.append(0.0)

func _sort_by_distance(a, b) -> bool:
	if not mario or not a.mario or not b.mario:
		return false
	return a.mario.global_position.distance_to(mario.global_position) < b.mario.global_position.distance_to(mario.global_position)

func _empty_obs() -> Array:
	var total_size = 8 + (max_enemies_observed * 4) + (max_allies_observed * 4) + RAY_COLUMNS * RAY_ROWS
	var obs := []
	obs.resize(total_size)
	obs.fill(0.0)
	return obs

func _empty_global_state() -> Array:
	if brawl_env and brawl_env.has_method("get_global_state_size"):
		var total_size = brawl_env.get_global_state_size()
		var state := []
		state.resize(total_size)
		state.fill(0.0)
		return state
	return []
