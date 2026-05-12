#!/usr/bin/env python3
"""
Script pour télécharger et préparer le corpus documentaire
FAO, EPPO, CIHEAM, etc.
"""

import os
import requests
import json
import PyPDF2
# from docx import Document  # Désactivé pour le moment
import re
from pathlib import Path
from typing import List, Dict
import time

class CorpusDownloader:
    def __init__(self, base_dir: str = "data/corpus"):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        
        # URLs des sources
        self.sources = {
            "fao_olive_manual": {
                "url": "http://www.fao.org/3/y5665e/y5665e.pdf",
                "filename": "fao_olive_production_manual.pdf",
                "type": "pdf",
                "language": "en"
            },
            "eppo_olive": {
                "url": "https://gd.eppo.int/taxon/OLAEU/datasheet",
                "filename": "eppo_olive_datasheet.html",
                "type": "html",
                "language": "en"
            }
        }
        
    def download_file(self, url: str, filename: str) -> bool:
        """Télécharger un fichier depuis une URL"""
        try:
            print(f"Téléchargement de {url}...")
            response = requests.get(url, stream=True, timeout=30)
            response.raise_for_status()
            
            file_path = self.base_dir / filename
            with open(file_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            
            print(f"Fichier sauvegardé: {file_path}")
            return True
            
        except Exception as e:
            print(f"Erreur téléchargement {url}: {e}")
            return False
    
    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """Extraire le texte d'un fichier PDF"""
        try:
            text = ""
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page_num in range(len(pdf_reader.pages)):
                    page = pdf_reader.pages[page_num]
                    text += page.extract_text() + "\n"
            return text
        except Exception as e:
            print(f"Erreur extraction PDF {pdf_path}: {e}")
            return ""
    
    def extract_text_from_docx(self, docx_path: str) -> str:
        """Extraire le texte d'un fichier DOCX"""
        try:
            # docx non disponible pour le moment
            print(f"Extraction DOCX non disponible: {docx_path}")
            return ""
        except Exception as e:
            print(f"Erreur extraction DOCX {docx_path}: {e}")
            return ""
    
    def clean_text(self, text: str) -> str:
        """Nettoyer le texte extrait"""
        # Supprimer les caractères non imprimables multiples
        text = re.sub(r'\n\s*\n', '\n\n', text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    
    def chunk_text(self, text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
        """Diviser le texte en chunks"""
        words = text.split()
        chunks = []
        
        for i in range(0, len(words), chunk_size - overlap):
            chunk_words = words[i:i + chunk_size]
            chunk = ' '.join(chunk_words)
            if len(chunk) > 100:  # Ignorer les chunks trop courts
                chunks.append(chunk)
        
        return chunks
    
    def process_document(self, file_path: str, source: str, doc_type: str = "general") -> List[Dict]:
        """Traiter un document et le diviser en chunks"""
        file_path = Path(file_path)
        
        if not file_path.exists():
            print(f"Fichier non trouvé: {file_path}")
            return []
        
        # Extraction du texte selon le type
        if file_path.suffix.lower() == '.pdf':
            text = self.extract_text_from_pdf(str(file_path))
        elif file_path.suffix.lower() == '.docx':
            text = self.extract_text_from_docx(str(file_path))
        elif file_path.suffix.lower() in ['.txt', '.html']:
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
        else:
            print(f"Type de fichier non supporté: {file_path.suffix}")
            return []
        
        if not text.strip():
            print(f"Aucun texte extrait de {file_path}")
            return []
        
        # Nettoyage
        text = self.clean_text(text)
        
        # Division en chunks
        chunks = self.chunk_text(text)
        
        # Créer les métadonnées
        processed_chunks = []
        for i, chunk in enumerate(chunks):
            processed_chunks.append({
                "text": chunk,
                "metadata": {
                    "source": source,
                    "file": str(file_path.name),
                    "chunk_id": i,
                    "type": doc_type,
                    "total_chunks": len(chunks)
                }
            })
        
        print(f"Traité {file_path.name}: {len(chunks)} chunks")
        return processed_chunks
    
    def download_all_sources(self) -> bool:
        """Télécharger toutes les sources"""
        success_count = 0
        
        for source_id, source_info in self.sources.items():
            if self.download_file(source_info["url"], source_info["filename"]):
                success_count += 1
            time.sleep(1)  # Pause entre les téléchargements
        
        print(f"Téléchargements réussis: {success_count}/{len(self.sources)}")
        return success_count > 0
    
    def create_demo_corpus(self):
        """Créer un corpus de démonstration"""
        demo_texts = [
            {
                "text": "L'olivier (Olea europaea) est un arbre fruitier cultivé principalement pour la production d'huile d'olive. Il est originaire du bassin méditerranéen et nécessite un climat chaud et sec.",
                "metadata": {"source": "demo", "type": "general", "topic": "botanique"}
            },
            {
                "text": "L'œil de paon (Spilocaea oleaginea) est la maladie la plus courante de l'olivier. Elle se caractérise par des taches circulaires sur les feuilles et peut réduire la production si elle n'est pas traitée.",
                "metadata": {"source": "demo", "type": "disease", "disease": "Peacock spot"}
            },
            {
                "text": "La taille de l'olivier s'effectue généralement en fin d'hiver. Elle vise à aérer la ramure, équilibrer la végétation et faciliter la récolte. Il faut éviter de tailler pendant les périodes de gel.",
                "metadata": {"source": "demo", "type": "practice", "topic": "pruning"}
            },
            {
                "text": "L'irrigation de l'olivier doit être modérée. Les besoins en eau sont plus élevés pendant la floraison et la formation des fruits. Un excès d'eau peut provoquer des maladies racinaires.",
                "metadata": {"source": "demo", "type": "practice", "topic": "irrigation"}
            },
            {
                "text": "L'anthracnose (Colletotrichum spp.) affecte les fruits et les feuilles de l'olivier. Elle provoque des chutes de fruits et des lésions noires sur les organes atteints. Le traitement préventif est recommandé.",
                "metadata": {"source": "demo", "type": "disease", "disease": "Anthracnose"}
            },
            {
                "text": "La récolte des olives s'effectue généralement entre octobre et janvier selon les variétés et les régions. Les olives vertes sont récoltées plus tôt que les olives noires.",
                "metadata": {"source": "demo", "type": "practice", "topic": "harvest"}
            }
        ]
        
        output_file = self.base_dir / "demo_corpus.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(demo_texts, f, ensure_ascii=False, indent=2)
        
        print(f"Corpus de démonstration créé: {output_file}")
        return output_file
    
    def process_all_documents(self) -> str:
        """Traiter tous les documents téléchargés"""
        all_chunks = []
        
        # Traiter les fichiers téléchargés
        for file_path in self.base_dir.glob("*"):
            if file_path.is_file() and file_path.suffix in ['.pdf', '.docx', '.txt', '.html']:
                source = file_path.stem
                chunks = self.process_document(str(file_path), source)
                all_chunks.extend(chunks)
        
        # Si aucun document, créer le corpus de démonstration
        if not all_chunks:
            print("Aucun document trouvé, création du corpus de démonstration")
            self.create_demo_corpus()
            # Charger le corpus de démo
            with open(self.base_dir / "demo_corpus.json", 'r', encoding='utf-8') as f:
                all_chunks = json.load(f)
        
        # Sauvegarder les chunks traités
        output_file = self.base_dir / "processed_chunks.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(all_chunks, f, ensure_ascii=False, indent=2)
        
        print(f"Corpus traité sauvegardé: {output_file}")
        print(f"Total chunks: {len(all_chunks)}")
        
        return str(output_file)

def main():
    """Fonction principale"""
    print("=== Préparation du corpus documentaire ===")
    
    downloader = CorpusDownloader()
    
    # Créer le corpus de démonstration directement
    print("\n1. Création du corpus de démonstration...")
    downloader.create_demo_corpus()
    
    # Traiter tous les documents
    print("\n2. Traitement des documents...")
    output_file = downloader.process_all_documents()
    
    print(f"\n=== Corpus préparé avec succès ===")
    print(f"Fichier de sortie: {output_file}")
    
    return output_file

if __name__ == "__main__":
    main()
