from fastapi import FastAPI, UploadFile, File, HTTPException
import uvicorn
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchaudio import transforms
import torchaudio
import io
import soundfile as sf

check_audio = FastAPI()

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
            nn.Linear(128, 35)
        )

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.first(x)
        x = self.second(x)
        return x

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

labels = torch.load('label.pth')
index_to_labels = {ind: lab for ind, lab in enumerate(labels)}

model = CheckAudio()
model.load_state_dict(torch.load('model_audio.pth', map_location=device))
model.to(device)
model.eval()

transform = transforms.MelSpectrogram(sample_rate=16000, n_mels=64)
max_len = 100

def change_audio(waveform, sample_rate):
    if sample_rate != 16000:
        resampler = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=16000)
        waveform = resampler(waveform)

    spec = transform(waveform).squeeze(0)

    if spec.shape[1] > max_len:
        spec = spec[:, :max_len]
    elif spec.shape[1] < max_len:
        spec = F.pad(spec, (0, max_len - spec.shape[1]))

    return spec

@check_audio.post('/predict')
async def predict_audio(file: UploadFile = File(...)):
    try:
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail='Пустой файл!')

        wf, sr = sf.read(io.BytesIO(data), dtype='float32')

        waveform = torch.tensor(wf)
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        else:
            waveform = waveform.T

        spec = change_audio(waveform, sr).unsqueeze(0).to(device)

        with torch.no_grad():
            y_pred = model(spec)
            pred = torch.argmax(y_pred, dim=1).item()

        return {"class": index_to_labels[pred]}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(check_audio, host='127.0.0.1', port=8000)
