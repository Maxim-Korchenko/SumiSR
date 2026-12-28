"""CPU benchmark for synthetic strokes only. No sharpening or cleanup filters."""
from train_lite import pair
import argparse
import json
import numpy as np
from PIL import Image
from sumi.engine import upscale


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model',default='lite',help='lite or a second set of weights, e.g. lite2.lite')
    a = parser.parse_args()
    seed, count = 31027, 128
    random = np.random.default_rng(seed)
    psnr, mae = [], []
    for _ in range(count):
        lr, hr = pair(random, images=True)
        rgb = np.repeat(lr[..., None], 3, axis=2)
        ref = hr.astype(np.float64)
        bic = np.asarray(Image.fromarray(lr).resize((192,192), Image.Resampling.BICUBIC))
        pred = upscale(rgb, a.model, (192,192))[:,:,0]
        delta = np.stack((bic, pred)) - ref
        mse = (delta**2).mean(axis=(1,2))
        psnr.append(10*np.log10(255**2 / np.maximum(mse,1.e-12)))
        mae.append(np.abs(delta).mean(axis=(1,2)))
    psnr = np.array(psnr)
    print(json.dumps(dict(dataset='synthetic grayscale, 48x48 -> 192x192',seed=seed,
                          examples=count, columns=['Pillow bicubic',a.model],
                          mean_psnr_db=psnr.mean(axis=0).round(4).tolist(),
                          mean_mae_0_255=np.mean(mae,axis=0).round(4).tolist(),
                          higher_psnr_count=int((psnr[:,1]>psnr[:,0]).sum())),indent=2))


if __name__ == '__main__':
    main()
