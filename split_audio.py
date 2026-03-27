import librosa
import soundfile as sf
import os

def split_audio(input_file, output_folder, duration=3):
    os.makedirs(output_folder, exist_ok=True)

    audio, sr = librosa.load(input_file, sr=None)
    total_samples = len(audio)
    samples_per_clip = sr * duration

    count = 0

    for i in range(0, total_samples, samples_per_clip):
        clip = audio[i:i + samples_per_clip]

        if len(clip) < samples_per_clip:
            break

        output_path = os.path.join(output_folder, f"clip_{count}.wav")
        sf.write(output_path, clip, sr)

        count += 1

    print(f"{count} clips created in {output_folder}")


split_audio("long_human.wav", "dataset/human")
split_audio("long_machine.wav", "dataset/machine")