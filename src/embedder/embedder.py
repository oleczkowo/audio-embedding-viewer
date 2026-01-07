import laion_clap
import torch
import numpy as np
import sys
from typing import Optional


class Embedder:
    def __init__(
            self,
            checkpoint_path: Optional[str] = None,
            amodel: str = 'HTSAT-base',
            enable_fusion: bool = False
            ):
        """
        Embedder class initializer (CLAP model)
        :param self
        :param checkpoint_path: path to a specific checkpoint (default if none)
        :type checkpoint_path: Optional[str]
        :param amodel: architecture model (default: 'HTSAT-base')
        :type amodel: str
        :param enable_fusion: Whether to enable fusion (default: False)
        :type enable_fusion: bool
        """
        self.__device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        self.__amodel = amodel
        self.__enable_fusion = enable_fusion
        self.__clap_model = self.__initialize_clap_model(checkpoint_path)

    def __initialize_clap_model(
            self, checkpoint_path: Optional[str] = None
            ) -> laion_clap.CLAP_Module:
        """Private method for initializing CLAP model"""
        try:
            model = laion_clap.CLAP_Module(
                amodel=self.__amodel,
                enable_fusion=self.__enable_fusion
            )
            model.to(self.__device)
            if checkpoint_path:
                print(f"Loading checkpoint from {checkpoint_path}...")
                model.load_ckpt(checkpoint_path)
            else:
                print("Checkpoint not specified, using default options.")
            model.eval()
            print(
                f"CLAP init complete. Model loaded to {self.__device}."
                )
            return model
        except Exception as e:
            print(
                f"ERROR: Failed to initialize CLAP model. Error: {e}",
                file=sys.stderr
                )
            sys.exit(1)

    def load_checkpoint(self, filepath: str):
        """Load a checkpoint for initialized CLAP module"""
        try:
            print(f"Loading new checkpoint from {filepath}...")
            self.__clap_model.load_ckpt(filepath)
            self.__clap_model.eval()
            print("Checkpoint loaded successfully.")
        except Exception as e:
            print(f"ERROR: Failed to load checkpoint. Error: {e}",
                  file=sys.stderr)
            raise

    @property
    def device(self):
        """Get the device being used."""
        return self.__device

    def get_text_embedding(self, text: str) -> np.ndarray:
        with torch.no_grad():
            text_embed: torch.Tensor = self.__clap_model.get_text_embedding(
                [text], use_tensor=True
            )
        return text_embed.squeeze(0).cpu().numpy().astype(np.float32)

    def get_audio_embedding(self, audio_path: str) -> np.ndarray:
        with torch.no_grad():
            audio_embed: torch.Tensor = (
                self.__clap_model.get_audio_embedding_from_filelist(
                    x=[audio_path],
                    use_tensor=True
                )
            )
        return audio_embed.squeeze(0).cpu().numpy().astype(np.float32)
