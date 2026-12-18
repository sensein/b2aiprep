import json
import logging
import typing as t
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from b2aiprep.prepare.dataset import BIDSDataset

_LOGGER = logging.getLogger(__name__)


def _note_software_versions(
    features: t.Dict[str, t.Any], software_versions: t.Optional[t.Set[str]], group: str
) -> None:
    """Add the senselab version(s) that computed *group* in a feature file: its ``groups`` entry, else the file's
    ``senselab``, else ``"unknown"`` for files that predate the record."""
    if software_versions is None:
        return
    record = features.get("software_versions") or {}
    version = (record.get("groups") or {}).get(group, record.get("senselab", "unknown"))
    software_versions.update(str(v) for v in (version if isinstance(version, list) else [version]))


def spectrogram_generator(
    audio_paths,
    dtype: t.Any = np.float16,
    software_versions: t.Optional[t.Set[str]] = None,
) -> t.Generator[t.Dict[str, t.Any], None, None]:
    """Load audio features from individual files and yield dictionaries amenable to HuggingFace's Dataset from_generator.

    *dtype* is the stored array type, which the caller takes from the feature's sidecar; the senselab version of
    each file read is added to *software_versions*.
    """
    audio_paths = sorted(
        audio_paths,
        # sort first by subject, then by task
        key=lambda x: (x.stem.split("_")[0], x.stem.split("_")[2]),
    )

    for wav_path in tqdm(audio_paths, total=len(audio_paths), desc="Extracting features"):
        output = {}
        pt_file = wav_path.parent / f"{wav_path.stem}_features.pt"
        device = 'cpu' # not checking for cuda because optimization would be minimal if any
        features = torch.load(pt_file, weights_only=False, map_location=torch.device(device))
        _note_software_versions(features, software_versions, "torchaudio")

        output["participant_id"] = BIDSDataset._extract_participant_id_from_path(wav_path)  # skip "sub-" prefix
        output["session_id"] = BIDSDataset._extract_session_id_from_path(wav_path)  # skip "ses-" prefix
        output["task_name"] = BIDSDataset._extract_task_name_from_path(wav_path)  # skip "task-" prefix

        spectrogram = features["torchaudio"].get("spectrogram", None)
        
        if spectrogram is not None:
            spectrogram = torch.tensor(spectrogram)
            if not torch.isnan(spectrogram).all().item():
                spectrogram = 10.0 * torch.log10(torch.maximum(spectrogram, torch.tensor(1e-10)))
                spectrogram = torch.maximum(spectrogram, spectrogram.max() - 80)
                spectrogram = spectrogram.numpy().astype(dtype)
                # skip every other column
                spectrogram = spectrogram[:, ::2]
                output["spectrogram"] = spectrogram
                output["n_frames"] = spectrogram.shape[-1]
            else:
                _LOGGER.warning(f"Spectrogram for {wav_path} found to be all NaNs. Skipping.")
                continue
        else:
            _LOGGER.warning(f"Spectrogram for {wav_path} not found. Likely sensitive file. Skipping.")
            continue
            

        yield output


def load_audio_features(
    audio_paths,
) -> t.Generator[t.Dict[str, t.Any], None, None]:
    """Load audio features from individual files and yield dictionaries amenable to HuggingFace's Dataset from_generator."""
    for wav_path in tqdm(audio_paths, total=len(audio_paths), desc="Extracting features"):
        wav_path = Path(wav_path).resolve()
        audio_dir = wav_path.parent
        features_dir = audio_dir.parent / "audio"

        output = {}
        # get the subject_id and session_id for this data
        # TODO: we should appropriately load these as FHIR resources to validate the data
        metadata_filepath = wav_path.parent.joinpath(wav_path.stem + ".json")
        metadata = json.loads(metadata_filepath.read_text())

        for item in metadata["item"]:
            if item["linkId"] == "record_id":
                output["subject_id"] = item["answer"][0]["valueString"]
            elif item["linkId"] == "recording_session_id":
                output["session_id"] = item["answer"][0]["valueString"]
            elif item["linkId"] == "recording_name":
                output["recording_name"] = item["answer"][0]["valueString"]
            elif item["linkId"] == "recording_duration":
                output["recording_duration"] = item["answer"][0]["valueString"]

        # feature_path = features_dir / f"{wav_path.stem}_transcription.txt"
        # with open(feature_path, "r", encoding="utf-8") as text_file:
        #     transcription = text_file.read()
        # output["transcription"] = transcription

        pt_file = features_dir / f"{wav_path.stem}_features.pt"
        device = 'cpu' # not checking for cuda because optimization would be minimal if any
        features = torch.load(pt_file, weights_only=False, map_location=torch.device(device))
        output["spectrogram"] = features["torchaudio"]["spectrogram"].numpy().astype(np.float32)
        # for feature_name in ["speaker_embedding", "specgram", "melfilterbank", "mfcc", "opensmile"]:
        #     feature_path = features_dir / f"{wav_path.stem}_{feature_name}.{file_extension}"
        #     if not feature_path.exists():
        #         continue
        #     if feature_name == "speaker_embedding":
        #         output["speaker_embedding"] = torch.load(feature_path)
        #     else:
        #         data = torch.load(feature_path)
        #         if len(data) == 1:
        #             key = next(iter(data.keys()))
        #             data[key] = data[key].numpy().astype(np.float32)
        #         output.update(torch.load(feature_path))

        # load transcription
        # feature_path = features_dir / f"{wav_path.stem}_transcription.txt"
        # if feature_path.exists():
        #     output["transcription"] = feature_path.read_text()

        yield output


def feature_extraction_generator(
    audio_paths: t.List[Path],
    feature_name: str,
    feature_class: t.Optional[str] = None,
    dtype: t.Any = np.float16,
    software_versions: t.Optional[t.Set[str]] = None,
) -> t.Generator[t.Dict[str, t.Any], None, None]:
    """Load audio features from individual files and yield dictionaries amenable to HuggingFace's Dataset from_generator.

    *dtype* is the stored array type, which the caller takes from the feature's sidecar; the senselab version of
    each file read is added to *software_versions*.
    """
    audio_paths = sorted(
        audio_paths,
        # sort first by subject, then by task
        key=lambda x: (x.stem.split("_")[0], x.stem.split("_")[2]),
    )
    if feature_name not in ("spectrogram", "mfcc"):
        _LOGGER.warning(f"Feature name {feature_name} has not been tested. Proceeding anyway.")

    for wav_path in tqdm(audio_paths, total=len(audio_paths), desc="Extracting features"):
        output = {}
        pt_file = wav_path.parent / f"{wav_path.stem}_features.pt"
        device = 'cpu' # not checking for cuda because optimization would be minimal if any
        features = torch.load(pt_file, weights_only=False, map_location=torch.device(device))
        _note_software_versions(features, software_versions, feature_class or feature_name)

        output["participant_id"] = BIDSDataset._extract_participant_id_from_path(wav_path)  # skip "sub-" prefix
        output["session_id"] = BIDSDataset._extract_session_id_from_path(wav_path)  # skip "ses-" prefix
        output["task_name"] = BIDSDataset._extract_task_name_from_path(wav_path)  # skip "task-" prefix

        if feature_class:
            data = features.get(feature_class, {}).get(feature_name, None)
        else:
            data = features.get(feature_name, None)
        
        if data is None:
            _LOGGER.warning(f"Feature {feature_name} for {wav_path} not found in feature file likely due to sensitive. Skipping.")
            continue

        # float() first: numpy has no bfloat16, which some extractors (ppgs) emit.
        data = torch.as_tensor(data).float()
        if torch.isnan(data).all().item():
            _LOGGER.warning(f"Feature {feature_name} for {wav_path} is all NaNs in feature file. Skipping.")
            continue
    
        if feature_name == "spectrogram":
            data = 10.0 * torch.log10(torch.maximum(data, torch.tensor(1e-10)))
            data = torch.maximum(data, data.max() - 80)
            data = data.numpy().astype(dtype)
        else:
            data = data.numpy().astype(dtype)

        if feature_name in ("spectrogram", "mfcc", "mel_spectrogram"):
            data = data[:, ::2]

        #remove meaningless extra dimensions
        if feature_class == "sparc" and data.shape[1] == 1: #time comes first for sparc
            data = np.squeeze(data, axis=1)
        elif feature_name == "ppgs" and data.shape[0] == 1: #3-dimensional, first is batch
            data = np.squeeze(data, axis=0)
        output[feature_name] = data
        time_dimension = -1 if feature_class != 'sparc' else 0
        output["n_frames"] = data.shape[time_dimension]
        yield output
