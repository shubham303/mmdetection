import torch
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, infer_device
from mmengine.analysis import get_model_complexity_info
from PIL import Image
import requests

model_id = "IDEA-Research/grounding-dino-tiny"
device = infer_device()

print("="*80)
print(f"Loading GroundingDino model: {model_id}")
print("="*80)

# Load the model and processor
model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id)
processor = AutoProcessor.from_pretrained(model_id)
print(f"Model loaded, moving to device: {device}")

# Prepare a sample input to understand the input format
print("\nPreparing sample inputs...")
image_url = "http://images.cocodataset.org/val2017/000000039769.jpg"
image = Image.open(requests.get(image_url, stream=True).raw)
text_labels = [["a cat", "a remote control"]]
inputs = processor(images=image, text=text_labels, return_tensors="pt")

# Get input shapes for complexity analysis
pixel_values_shape = tuple(inputs['pixel_values'].shape)
input_ids_shape = tuple(inputs['input_ids'].shape)

print(f"Image input shape (pixel_values): {pixel_values_shape}")
print(f"Text input shape (input_ids): {input_ids_shape}")

# Create a wrapper function for mmengine analysis
# GroundingDino expects dict inputs: pixel_values, input_ids, attention_mask, etc.
def input_constructor(input_shape):
    """Construct inputs for GroundingDino model."""
    # input_shape should be a dict with the shapes
    batch_size = 1
    # Image inputs
    pixel_values = torch.randn(batch_size, 3, 800, 1066)  # Standard GroundingDino image size
    # Text inputs (max length typically 256)
    input_ids = torch.randint(0, 30000, (batch_size, 256))
    attention_mask = torch.ones(batch_size, 256, dtype=torch.long)

    return {
        'pixel_values': pixel_values,
        'input_ids': input_ids,
        'attention_mask': attention_mask
    }

print("\n" + "="*80)
print("Running mmengine complexity analysis...")
print("="*80)

# Wrap the model to handle dict inputs properly for mmengine
class GroundingDinoWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixel_values, input_ids, attention_mask):
        return self.model(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask
        )

wrapped_model = GroundingDinoWrapper(model)

# Create input shapes tuple for mmengine
# (batch_size, channels, height, width) for images
# (batch_size, sequence_length) for text
input_shapes = {
    'pixel_values': (1, 3, 800, 1066),
    'input_ids': (1, 256),
    'attention_mask': (1, 256)
}

# Analyze model complexity
try:
    # Use the actual inputs from the processor for accurate analysis
    print(f"Analyzing with image shape: {pixel_values_shape}")
    print(f"Analyzing with text shape: {input_ids_shape}")

    analysis_results = get_model_complexity_info(
        wrapped_model,
        input_shape=(pixel_values_shape, input_ids_shape, tuple(inputs['attention_mask'].shape))
    )

    print("\n" + "="*80)
    print("Model Complexity Analysis Results")
    print("="*80)
    print(f"FLOPs: {analysis_results['flops_str']}")
    print(f"Parameters: {analysis_results['params_str']}")
    print(f"Activations: {analysis_results['activations_str']}")

    print("\n" + "="*80)
    print("Detailed Architecture Table:")
    print("="*80)
    print(analysis_results['out_table'])

    print("\n" + "="*80)
    print("Architecture Summary:")
    print("="*80)
    print(analysis_results['out_arch'])

except Exception as e:
    print(f"\nError during complexity analysis: {e}")
    print(f"Error type: {type(e)}")
    import traceback
    traceback.print_exc()
    print("\nFalling back to manual parameter counting...")

    # Manual parameter counting
    model = model.to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    non_trainable_params = total_params - trainable_params

    print("\n" + "="*80)
    print("Model Parameter Statistics")
    print("="*80)
    print(f"Total parameters: {total_params:,} ({total_params / 1e6:.2f}M)")
    print(f"Trainable parameters: {trainable_params:,} ({trainable_params / 1e6:.2f}M)")
    print(f"Non-trainable parameters: {non_trainable_params:,} ({non_trainable_params / 1e6:.2f}M)")

    # Parameter breakdown by module
    print("\n" + "="*80)
    print("Parameter breakdown by module:")
    print("="*80)

    for name, module in model.named_children():
        num_params = sum(p.numel() for p in module.parameters())
        print(f"{name}: {num_params:,} ({num_params / 1e6:.2f}M)")

print("\n" + "="*80)
