"""Local inference and lossless preview. Run from the project root."""
from contextlib import asynccontextmanager
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter, time
from uuid import uuid4

import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import numpy as np
import uvicorn
from fastapi import FastAPI, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from starlette.middleware.trustedhost import TrustedHostMiddleware

from sumi.engine import DEVICE, available, model_key, upscale
from sumi.lineart import finish

WEB = Path(__file__).with_name('web')
worker = Lock()


@asynccontextmanager
async def lifespan(app):
    with TemporaryDirectory(prefix='sumisr-') as folder:
        app.state.folder = Path(folder)
        app.state.last_model = None
        yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=['localhost', '127.0.0.1', 'testserver'])


@app.get('/api/models')
def models():
    return dict(device=DEVICE, models={k: val[0] for k, val in available().items()})


def save_result(folder, rgb, alpha):
    out = Image.fromarray(rgb)
    if alpha is not None:
        out.putalpha(alpha)
    token = uuid4().hex
    out.save(folder/f'{token}.png', compress_level=2)
    return token


def model_result(folder, im, model, size, alpha):
    # The unfiltered preview doubles as a one-entry, lossless disk cache.
    # The worker lock covers lookup, inference and replacement.
    key = (model_key(model), size, im.size, sha256(np.asarray(im)).digest())
    last = app.state.last_model
    if last and last[0] == key:
        path = folder / f'{last[1]}.png'
        if path.is_file():
            with Image.open(path) as cached:
                rgb = np.asarray(cached.convert('RGB'))
            return rgb, last[1]
    rgb = upscale(np.array(im.convert('RGB')), model, size)
    token = save_result(folder, rgb, alpha)
    app.state.last_model = key, token
    return rgb, token


@app.post('/api/restore')
def restore(file: UploadFile, model: str = Form(), width: int = Form(), height: int = Form(),
            clean: int = Form(0, ge=0, le=100), sharp: int = Form(0, ge=0, le=100)):
    if model not in available():
        raise HTTPException(400, 'Выберите установленную модель.')
    if not worker.acquire(blocking=False):
        raise HTTPException(409, 'Уже идёт обработка. Дождитесь её завершения.')
    try:
        try:
            with Image.open(file.file) as source:
                if source.width * source.height > 12_000_000:
                    raise HTTPException(400, 'Исходник превышает 12 Мп.')
                im = ImageOps.exif_transpose(source).convert('RGBA')
        except (OSError, Image.DecompressionBombError, ValueError):
            raise HTTPException(400, 'Не удалось прочитать изображение.')
        w, h = im.size
        if not (w <= width <= w*4 and h <= height <= h*4):
            raise HTTPException(400, f'Допустимо от {w} × {h} до {w*4} × {h*4} px.')
        if width*height > 40_000_000 or max(width, height) > 30000:
            raise HTTPException(400, 'Максимум 40 Мп и 30 000 px по длинной стороне.')
        folder = app.state.folder
        for path in folder.glob('*.*'):
            if time() - path.stat().st_mtime > 86400:
                path.unlink(missing_ok=True)
        started = perf_counter()
        size = width, height
        alpha = im.getchannel('A')
        alpha = (alpha.resize(size, Image.Resampling.LANCZOS)
                 if alpha.getextrema()[0] < 255 else None)
        rgb, base_id = model_result(folder, im, model, size, alpha)
        token = base_id
        if clean or sharp:
            result = finish(rgb, min(width / w, height / h), clean, sharp)
            token = save_result(folder, result, alpha)
        return dict(id=token, base_id=base_id, seconds=round(perf_counter()-started, 2))
    except ValueError as err:
        raise HTTPException(400, str(err)) from err
    except (MemoryError, RuntimeError) as err:
        raise HTTPException(500, 'Ошибка обработки. Уменьшите размер или выберите другую модель.') from err
    finally:
        worker.release()


@app.get('/api/image/{token}/{fmt}')
def image(token: str, fmt: str):
    if len(token) != 32 or not token.isalnum() or fmt not in ('png', 'jpg', 'webp'):
        raise HTTPException(404)
    path = app.state.folder/f'{token}.png'
    if not path.is_file():
        raise HTTPException(404, 'Срок хранения истёк. Запустите обработку ещё раз.')
    if fmt == 'png':
        return FileResponse(path)
    with worker, Image.open(path) as im:
        dest = path.with_suffix('.'+fmt)
        if not dest.exists():
            if fmt == 'jpg':
                bg = Image.new('RGB', im.size, 'white')
                bg.paste(im, mask=im.getchannel('A') if 'A' in im.getbands() else None)
                bg.save(dest, quality=95, subsampling=0)
            else:
                if max(im.size) > 16383:
                    raise HTTPException(400, 'Для WebP максимальная сторона 16 383 px. Выберите PNG или JPEG.')
                im.save(dest, lossless=True, method=3)
    return FileResponse(dest)


app.mount('/', StaticFiles(directory=WEB, html=True))

class LocalServer(uvicorn.Server):
    async def startup(self, sockets=None):
        await super().startup(sockets=sockets)
        if self.started:
            print(f'* Running on local URL:  http://{self.config.host}:{self.config.port}', flush=True)
            print('* Press Ctrl+C to stop.', flush=True)
            if '--open' in sys.argv:
                import webbrowser
                webbrowser.open(f'http://{self.config.host}:{self.config.port}')


if __name__ == '__main__':
    config = uvicorn.Config(app, host='127.0.0.1', port=7861,
                            log_level='warning', access_log=False)
    try:
        LocalServer(config).run()
    except KeyboardInterrupt:
        pass
