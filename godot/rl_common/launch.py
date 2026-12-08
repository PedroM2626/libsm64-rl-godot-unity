"""How the trainers tell an exported binary which training scene to open."""


def scene_arguments(env_path, scene):
    """Extra GodotEnv keyword arguments that open `scene` in the binary.

    godot_rl turns each extra argument into "--key=value" and splits the command line on
    spaces, so this is how the engine's own "--scene <path>" option gets through.
    Nothing is needed in the editor, where you press Play on the scene yourself.
    """
    if env_path is None or not scene:
        return {}
    return {"rl_launch": f"scene --scene {scene}"}
