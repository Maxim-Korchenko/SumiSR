"""Show the real tensor shapes of a forward pass. No downloads or training."""
import argparse
from pathlib import Path
import torch
from sumi.model import Sumi6


def describe(label):
    def show(module, args, output):
        print(f'{label:<26} {str(list(args[0].shape)):<20} -> {list(output.shape)}')
    return show


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, help='optional best.pt or latest.pt')
    parser.add_argument('--cpu', action='store_true')
    a = parser.parse_args()
    device = 'cuda' if torch.cuda.is_available() and not a.cpu else 'cpu'
    torch.manual_seed(42)
    model = Sumi6()
    if a.weights:
        state = torch.load(a.weights, map_location='cpu', weights_only=True)
        if state['arch'] != 'sumi6-v1':
            raise SystemExit('Expected a Sumi-6 checkpoint.')
        model.load_state_dict(state['ema'])
        print('Trained weights, step', state['step'])
    else:
        print('Random weights. Demonstration only.')
    model.to(device).eval()
    print('Device:', torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU')
    print('Trainable parameters:', sum(p.numel() for p in model.parameters() if p.requires_grad))
    print('Shape order: [batch, channels, height, width]')
    model.color.register_forward_hook(describe('RGB convolution'))
    model.guide.register_forward_hook(describe('Sobel branch'))
    for i, block in enumerate(model.body):
        if i == 0:
            for j, layer in enumerate(block.dense[0].layers):
                layer.register_forward_hook(describe(f'  Dense 1 / conv {j+1}'))
        block.register_forward_hook(describe(f'RRDB {i+1}'))
    model.mix.register_forward_hook(describe('Mix'))
    for i, layer in enumerate(model.head):
        layer.register_forward_hook(describe(f'Head {i+1}: {type(layer).__name__}'))
    model.register_forward_hook(describe('Sumi-6 total'))
    with torch.inference_mode():
        x = torch.rand(1, 3, 48, 48, device=device)
        y = model(x)
        if tuple(y.shape) != (1, 3, 192, 192) or not torch.isfinite(y).all().item():
            raise SystemExit('Unexpected model output.')
    print('Forward pass complete. No weights changed.')


if __name__ == '__main__':
    main()
