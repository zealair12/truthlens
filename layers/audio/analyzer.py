"""Audio analysis for AI-generated speech/audio detection."""
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
import subprocess
import json
import librosa
import warnings

warnings.filterwarnings('ignore')

# AI TTS software keywords
AI_AUDIO_KEYWORDS = [
    "elevenlabs", "eleven labs", "coqui", "tortoise", "bark",
    "xtts", "valle", "voicecraft", "resemble", "descript",
    "murf", "play.ht", "wellsaid", "lovo", "speechify",
    "amazon polly", "google tts", "azure speech", "ibm watson"
]


def extract_audio_metadata(audio_path: Path) -> Dict[str, Any]:
    """
    Extract metadata from audio file.
    """
    metadata = {
        "software": None,
        "encoder": None,
        "duration": None,
        "sample_rate": None,
        "channels": None,
        "bit_depth": None,
        "format": None,
        "raw_metadata": {}
    }
    
    # Use FFprobe for metadata
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json", 
             "-show_format", "-show_streams", str(audio_path)],
            capture_output=True,
            text=True,
            timeout=10
        )
        if result.returncode == 0:
            data = json.loads(result.stdout)
            
            # Format info
            fmt = data.get("format", {})
            metadata["duration"] = float(fmt.get("duration", 0))
            metadata["format"] = fmt.get("format_name")
            
            # Tags
            tags = fmt.get("tags", {})
            metadata["software"] = tags.get("encoder", tags.get("software", tags.get("comment")))
            metadata["encoder"] = tags.get("encoder")
            
            # Stream info
            for stream in data.get("streams", []):
                if stream.get("codec_type") == "audio":
                    metadata["sample_rate"] = int(stream.get("sample_rate", 0))
                    metadata["channels"] = stream.get("channels")
                    metadata["bit_depth"] = stream.get("bits_per_sample")
                    break
            
            metadata["raw_metadata"] = data
    except Exception:
        pass
    
    return metadata


def analyze_spectral_features(audio_path: Path) -> Tuple[float, List[str], Dict[str, Any]]:
    """
    Analyze spectral features for synthetic speech detection.
    Returns (score, artifacts, features).
    """
    artifacts = []
    score = 0.0
    features = {}
    
    try:
        # Load audio
        y, sr = librosa.load(str(audio_path), sr=16000, mono=True)
        
        if len(y) == 0:
            return 0.0, ["empty_audio"], {}
        
        features["duration_seconds"] = len(y) / sr
        features["sample_rate"] = sr
        
        # 1. Mel-spectrogram analysis
        mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
        mel_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        # Check for unusual frequency patterns
        mel_std = np.std(mel_db)
        mel_mean = np.mean(mel_db)
        features["mel_std"] = float(mel_std)
        features["mel_mean"] = float(mel_mean)
        
        # AI-generated audio often has more uniform spectral distribution
        if mel_std < 8:
            score += 0.15
            artifacts.append("uniform_spectral_distribution")
        
        # 2. MFCC analysis (voice characteristics)
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        mfcc_delta = librosa.feature.delta(mfccs)
        
        # Check MFCC variance (natural speech has more variation)
        mfcc_var = np.var(mfccs, axis=1)
        avg_mfcc_var = np.mean(mfcc_var)
        features["mfcc_variance"] = float(avg_mfcc_var)
        
        if avg_mfcc_var < 50:  # Low variance suggests synthetic
            score += 0.15
            artifacts.append("low_mfcc_variance")
        
        # 3. Pitch analysis
        pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
        pitch_values = []
        for t in range(pitches.shape[1]):
            index = magnitudes[:, t].argmax()
            pitch = pitches[index, t]
            if pitch > 0:
                pitch_values.append(pitch)
        
        if pitch_values:
            pitch_std = np.std(pitch_values)
            pitch_mean = np.mean(pitch_values)
            features["pitch_mean"] = float(pitch_mean)
            features["pitch_std"] = float(pitch_std)
            
            # Synthetic speech often has unnaturally consistent pitch
            if pitch_std < 20:
                score += 0.15
                artifacts.append("unnaturally_consistent_pitch")
        
        # 4. Zero-crossing rate (rhythm/naturalness)
        zcr = librosa.feature.zero_crossing_rate(y)
        zcr_std = np.std(zcr)
        features["zcr_std"] = float(zcr_std)
        
        if zcr_std < 0.02:
            score += 0.1
            artifacts.append("uniform_rhythm_pattern")
        
        # 5. Spectral centroid (brightness)
        spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
        centroid_std = np.std(spectral_centroid)
        features["spectral_centroid_std"] = float(centroid_std)
        
        if centroid_std < 200:
            score += 0.1
            artifacts.append("uniform_spectral_brightness")
        
        # 6. Check for unnatural silence patterns
        # Split by silence
        intervals = librosa.effects.split(y, top_db=30)
        if len(intervals) > 0:
            silence_durations = []
            for i in range(1, len(intervals)):
                silence_start = intervals[i-1][1]
                silence_end = intervals[i][0]
                silence_durations.append((silence_end - silence_start) / sr)
            
            if silence_durations:
                silence_std = np.std(silence_durations)
                features["silence_pattern_std"] = float(silence_std)
                
                # Very uniform silences suggest TTS
                if silence_std < 0.05 and len(silence_durations) > 3:
                    score += 0.1
                    artifacts.append("uniform_silence_patterns")
        
        # 7. Harmonic-to-noise ratio
        harmonic, percussive = librosa.effects.hpss(y)
        hnr = np.mean(np.abs(harmonic)) / (np.mean(np.abs(percussive)) + 1e-6)
        features["harmonic_noise_ratio"] = float(hnr)
        
        # Very high HNR can indicate synthetic voice
        if hnr > 10:
            score += 0.1
            artifacts.append("unusually_clean_harmonics")
        
    except Exception as e:
        artifacts.append(f"analysis_error:{str(e)[:50]}")
    
    return min(score, 1.0), artifacts, features


def analyze_voice_characteristics(audio_path: Path) -> Tuple[float, List[str], Dict[str, Any]]:
    """
    Analyze voice-specific characteristics.
    Returns (score, artifacts, characteristics).
    """
    artifacts = []
    score = 0.0
    characteristics = {}
    
    try:
        y, sr = librosa.load(str(audio_path), sr=16000, mono=True)
        
        if len(y) == 0:
            return 0.0, [], {}
        
        # 1. Formant-like analysis using spectral peaks
        # (Simplified - full formant analysis requires specialized libraries)
        spec = np.abs(librosa.stft(y))
        spec_mean = np.mean(spec, axis=1)
        
        # Find spectral peaks (formant approximation)
        from scipy.signal import find_peaks
        peaks, _ = find_peaks(spec_mean, height=np.mean(spec_mean))
        
        if len(peaks) > 0:
            characteristics["num_spectral_peaks"] = len(peaks)
            
            # Natural speech typically has 3-5 prominent formants
            if len(peaks) < 3:
                score += 0.1
                artifacts.append("few_formant_peaks")
        
        # 2. Check for breath sounds (natural speech has them)
        # High frequency energy in pauses
        intervals = librosa.effects.split(y, top_db=40)
        has_breath_sounds = False
        
        for i in range(1, len(intervals)):
            pause_start = intervals[i-1][1]
            pause_end = intervals[i][0]
            if pause_end - pause_start > sr * 0.1:  # Pause > 100ms
                pause_audio = y[pause_start:pause_end]
                if len(pause_audio) > 0:
                    pause_spec = np.abs(librosa.stft(pause_audio))
                    high_freq_energy = np.mean(pause_spec[len(pause_spec)//2:, :])
                    if high_freq_energy > 0.01:
                        has_breath_sounds = True
                        break
        
        characteristics["has_breath_sounds"] = has_breath_sounds
        if not has_breath_sounds and len(intervals) > 3:
            score += 0.1
            artifacts.append("no_breath_sounds_detected")
        
        # 3. Prosody analysis (intonation patterns)
        # Check for natural pitch contours
        pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
        pitch_contour = []
        for t in range(pitches.shape[1]):
            index = magnitudes[:, t].argmax()
            pitch = pitches[index, t]
            if pitch > 0:
                pitch_contour.append(pitch)
        
        if len(pitch_contour) > 10:
            # Check for pitch reset at phrase boundaries
            pitch_diff = np.diff(pitch_contour)
            large_changes = np.sum(np.abs(pitch_diff) > 50)
            characteristics["pitch_resets"] = int(large_changes)
            
            # Natural speech has pitch resets; TTS often doesn't
            if large_changes < 2 and len(pitch_contour) > 50:
                score += 0.1
                artifacts.append("monotonous_intonation")
        
    except Exception as e:
        artifacts.append(f"voice_analysis_error:{str(e)[:50]}")
    
    return min(score, 1.0), artifacts, characteristics


def analyze_metadata_score(metadata: Dict[str, Any]) -> Tuple[float, List[str]]:
    """
    Analyze audio metadata for AI generation indicators.
    """
    score = 0.0
    flags = []
    
    # Check software/encoder for AI tools
    software = (metadata.get("software") or "").lower()
    encoder = (metadata.get("encoder") or "").lower()
    combined = f"{software} {encoder}"
    
    for keyword in AI_AUDIO_KEYWORDS:
        if keyword in combined:
            score += 0.4
            flags.append(f"ai_tts_software_detected:{keyword}")
            break
    
    # Unusual sample rates for speech
    sample_rate = metadata.get("sample_rate", 0)
    if sample_rate and sample_rate not in [8000, 16000, 22050, 44100, 48000]:
        score += 0.1
        flags.append(f"unusual_sample_rate:{sample_rate}")
    
    # Very short duration might be a TTS test
    duration = metadata.get("duration", 0)
    if duration and duration < 1:
        score += 0.1
        flags.append("very_short_clip")
    
    return min(score, 1.0), flags


def analyze_audio(audio_path: Path) -> Dict[str, Any]:
    """
    Full audio analysis pipeline.
    Returns comprehensive analysis results.
    """
    import time
    start_time = time.time()
    
    # Layer 1: Metadata Analysis (15% weight)
    metadata = extract_audio_metadata(audio_path)
    metadata_score, metadata_flags = analyze_metadata_score(metadata)
    
    # Layer 2: Spectral Analysis (50% weight)
    spectral_score, spectral_artifacts, spectral_features = analyze_spectral_features(audio_path)
    
    # Layer 3: Voice Characteristics (35% weight)
    voice_score, voice_artifacts, voice_chars = analyze_voice_characteristics(audio_path)
    
    # Combine scores with weights
    overall_score = (
        0.15 * metadata_score +
        0.50 * spectral_score +
        0.35 * voice_score
    )
    
    # Combine all artifacts
    all_artifacts = metadata_flags + spectral_artifacts + voice_artifacts
    
    # Generate label
    if overall_score < 0.3:
        label = "Likely Authentic"
    elif overall_score < 0.6:
        label = "Uncertain"
    elif overall_score < 0.8:
        label = "Likely AI-Generated"
    else:
        label = "High Confidence AI"
    
    # Generate explanations
    explanations = []
    if metadata_flags:
        explanations.append(f"Metadata analysis: {', '.join(metadata_flags)}")
    if spectral_artifacts:
        explanations.append(f"Spectral analysis: {', '.join(spectral_artifacts)}")
    if voice_artifacts:
        explanations.append(f"Voice analysis: {', '.join(voice_artifacts)}")
    if not explanations:
        explanations.append("No significant synthetic speech indicators detected")
    
    processing_time = time.time() - start_time
    
    return {
        "overall_score": round(overall_score, 3),
        "label": label,
        "layer_scores": {
            "metadata": round(metadata_score, 3),
            "spectral": round(spectral_score, 3),
            "voice": round(voice_score, 3)
        },
        "detected_artifacts": all_artifacts,
        "explanations": explanations,
        "processing_time_seconds": round(processing_time, 2),
        "voice_characteristics": {
            "duration_seconds": spectral_features.get("duration_seconds"),
            "pitch_mean": spectral_features.get("pitch_mean"),
            "pitch_std": spectral_features.get("pitch_std"),
            "has_breath_sounds": voice_chars.get("has_breath_sounds"),
            "mfcc_variance": spectral_features.get("mfcc_variance"),
            "sample_rate": metadata.get("sample_rate")
        }
    }

