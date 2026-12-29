import os
import re
import zipfile
from pathlib import Path
import gdown
from floor_segmentation import logger
from floor_segmentation.utils.dataset_paths import find_dataset_dir
from floor_segmentation.entity.config_entity import DataIngestionConfig



class DataIngestion:
    def __init__(self, config: DataIngestionConfig):
        self.config = config


    
     
    def download_file(self)-> str:
        '''
        Fetch data from the url
        '''

        try: 
            dataset_url = self.config.source_URL
            zip_download_dir = self.config.local_data_file
            Path(zip_download_dir).parent.mkdir(parents=True, exist_ok=True)
            logger.info(f"Downloading data from {dataset_url} into file {zip_download_dir}")

            drive_match = re.search(r"https?://drive\.google\.com/file/d/([\w-]+)", dataset_url)
            download_url = (
                f"https://drive.google.com/uc?id={drive_match.group(1)}"
                if drive_match else dataset_url
            )
            downloaded = gdown.download(download_url, str(zip_download_dir))
            if not downloaded or not zipfile.is_zipfile(zip_download_dir):
                raise ValueError(f"Download did not produce a ZIP file: {zip_download_dir}")

            logger.info(f"Downloaded data from {dataset_url} into file {zip_download_dir}")

        except Exception as e:
            raise e
        
    
    def extract_zip_file(self):
        """
        zip_file_path: str
        Extracts the zip file into the data directory
        Function returns None
        """
        unzip_path = self.config.unzip_dir
        os.makedirs(unzip_path, exist_ok=True)
        with zipfile.ZipFile(self.config.local_data_file, 'r') as zip_ref:
            zip_ref.extractall(unzip_path)

        dataset_dir = find_dataset_dir(unzip_path)
        if dataset_dir != Path(unzip_path):
            archive = Path(self.config.local_data_file)
            source_key = Path(unzip_path).name
            named_archive = archive.parent / f"{source_key}__{dataset_dir.name}.zip"
            if archive != named_archive:
                archive.replace(named_archive)
            logger.info(f"Dataset extracted to {dataset_dir}; archive saved to {named_archive}")
