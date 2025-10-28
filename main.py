from fastapi import FastAPI, UploadFile, File, HTTPException
import uvicorn
import torch
import torch.nn as nn
from torchaudio import transforms
import io
import soundfile as sf
from pydub import AudioSegment
import numpy as np

class CheckAudio(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((8, 8))
        )
        self.second = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.first(x)
        x = self.second(x)
        return x

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

transform = transforms.MelSpectrogram(
    sample_rate=22050,
    n_mels=64
)

max_len = 500
genres = torch.load('labels (2).pth')
index_to_labels = {ind: lab for ind, lab in enumerate(genres)}

model = CheckAudio()
model.load_state_dict(torch.load('model (5).pth', map_location=device))
model.to(device)
model.eval()

def change_audio(waveform, sample_rate):

    if sample_rate != 22050:
        resampler = transforms.Resample(orig_freq=sample_rate, new_freq=22050)
        waveform = resampler(waveform)

    spec = transform(waveform)
    if spec.shape[0] > 1:
        spec = spec.mean(dim=0, keepdim=True)
    if spec.shape[2] > max_len:
        spec = spec[:, :, :max_len]
    elif spec.shape[2] < max_len:
        pad_amount = max_len - spec.shape[2]
        spec = torch.nn.functional.pad(spec, (0, pad_amount))

    return spec

def convert_to_wav(data: bytes) -> tuple[torch.Tensor, int]:
    try:
        audio = AudioSegment.from_file(io.BytesIO(data))
        samples = np.array(audio.get_array_of_samples()).astype('float32') / (2**15)
        waveform = torch.tensor(samples).unsqueeze(0)
        sample_rate = audio.frame_rate
        return waveform, sample_rate
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Ошибка конвертации: {str(e)}")

audio_app = FastAPI()

@audio_app.post('/predict/')
async def check_audio_kg(file: UploadFile = File(...)):
    try:
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail='Файл не добавлен')

        wf, sr = sf.read(io.BytesIO(data), dtype='float32')
        wf = torch.tensor(wf).T

        spec = change_audio(wf, sr).unsqueeze(0).to(device)

        with torch.no_grad():
            y_pred = model(spec)
            pred = torch.argmax(y_pred, dim=1).item()

        return {
            "Индекс": pred,
            "Жанр": index_to_labels[pred]
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(audio_app, host='127.0.0.1', port=8000)