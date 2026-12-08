extends Resource
class_name TeamConfig

@export var team_name: String = "Team"
@export var team_color: Color = Color(1, 1, 1, 1)
@export var team_texture: Texture2D
@export var team_size: int = 2
## ONNX policy that drives this team. Leave empty to train or to play by hand.
@export_file("*.onnx") var onnx_model_path: String = ""
