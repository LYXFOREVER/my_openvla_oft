import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file
import pickle
from experiments.robot.libero.run_libero_eval import GenerateConfig
from experiments.robot.openvla_utils import get_action_head, get_processor, get_proprio_projector, get_vla, get_vla_action
from prismatic.vla.constants import NUM_ACTIONS_CHUNK, PROPRIO_DIM
from vggt.vggt.models.vggt import VGGT
from vggt.vggt.utils.load_fn import load_and_preprocess_images
import os

# 加载主干模型的分片文件
main_model_shards = ["/data7/Users/lyx/.cache/huggingface/hub/models--moojink--openvla-7b-oft-finetuned-libero-spatial/snapshots/6d0231af0e48c5985f1ff86908f4674b84bc049b/model-00001-of-00004.safetensors", "/data7/Users/lyx/.cache/huggingface/hub/models--moojink--openvla-7b-oft-finetuned-libero-spatial/snapshots/6d0231af0e48c5985f1ff86908f4674b84bc049b/model-00002-of-00004.safetensors", "/data7/Users/lyx/.cache/huggingface/hub/models--moojink--openvla-7b-oft-finetuned-libero-spatial/snapshots/6d0231af0e48c5985f1ff86908f4674b84bc049b/model-00003-of-00004.safetensors", "/data7/Users/lyx/.cache/huggingface/hub/models--moojink--openvla-7b-oft-finetuned-libero-spatial/snapshots/6d0231af0e48c5985f1ff86908f4674b84bc049b/model-00004-of-00004.safetensors"]
main_model_state_dict = {}
for shard in main_model_shards:
    shard_state_dict = load_file(shard)
    main_model_state_dict.update(shard_state_dict)

# 加载新视觉编码器的分片文件
vision_encoder_shards = ["/data7/Users/lyx/.cache/huggingface/hub/models--facebook--VGGT-1B/snapshots/860abec7937da0a4c03c41d3c269c366e82abdf9/model.safetensors"]
vision_encoder_state_dict = {}
for shard in vision_encoder_shards:
    shard_state_dict = load_file(shard)
    vision_encoder_state_dict.update(shard_state_dict)



# 创建主干模型和视觉编码器的实例
main_model = None
vision_encoder = None

# 创建完整的模型
class CombinedModel(nn.Module):
    def __init__(self, main_model, vision_encoder):
        super(CombinedModel, self).__init__()
        self.main_model = main_model
        self.vision_encoder = vision_encoder

    def forward(self, x):
        vision_features = self.vision_encoder(x)
        output = self.main_model(vision_features)
        return output

combined_model = CombinedModel(main_model, vision_encoder)

cfg = GenerateConfig(
    pretrained_checkpoint = "moojink/openvla-7b-oft-finetuned-libero-spatial",
    use_l1_regression = True,
    use_diffusion = False,
    use_film = False,
    num_images_in_input = 2,
    use_proprio = True,
    load_in_8bit = False,
    load_in_4bit = False,
    center_crop = True,
    num_open_loop_steps = NUM_ACTIONS_CHUNK,
    unnorm_key = "libero_spatial_no_noops",
)

combined_model.main_model = get_vla(cfg)

combined_model.vision_encoder = VGGT.from_pretrained("/data7/Users/lyx/.cache/huggingface/hub/models--facebook--VGGT-1B/snapshots/860abec7937da0a4c03c41d3c269c366e82abdf9")

def shard_state_dict(state_dict, max_shard_size_mb=5 * 1024 * 1024):
    shard_size = 0
    shard_index = 0
    shards = []
    current_shard = {}

    for key, tensor in state_dict.items():
        tensor_size_mb = tensor.storage().nbytes() / (1024 * 1024)
        if shard_size + tensor_size_mb > max_shard_size_mb:
            shards.append(current_shard)
            current_shard = {}
            shard_size = 0
            shard_index += 1

        current_shard[key] = tensor
        shard_size += tensor_size_mb

    if current_shard:
        shards.append(current_shard)

    return shards


# 保存合并后的模型权重（可选）
combined_state_dict = combined_model.state_dict()
shards = shard_state_dict(combined_state_dict,)

# 保存分片到文件
output_dir = "/data7/Users/lyx/.cache/huggingface/hub/test--combinemodel"
os.makedirs(output_dir, exist_ok=True)

for i, shard in enumerate(shards):
    shard_path = os.path.join(output_dir, f"shard_{i}.safetensors")
    save_file(shard, shard_path)
    print(f"Saved shard {i} to {shard_path}")