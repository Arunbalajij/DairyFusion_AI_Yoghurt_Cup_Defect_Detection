import json
from pathlib import Path
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from openai import OpenAI

# ==============================================================================
# 1. CREATE A STRUCTURED KNOWLEDGE BASE (ALL 12 CLASSES)
# ==============================================================================
DEFECT_KB = [
    {
        "class_name": "cup",
        "category": "Base Container",
        "severity": "None",
        "description": "Standard intact yoghurt cup container with no visible physical, liquid, or foreign-body defects.",
        "root_cause": "Normal production state.",
        "action": "Approve container for sealing and downstream packaging.",
    },
    {
        "class_name": "dustparticle",
        "category": "Physical Contaminant",
        "severity": "High",
        "description": "Airborne dust or fine particulate matter settled on the cup rim or yoghurt surface.",
        "root_cause": "Compromised cleanroom filtration, open filling zone exposure, or dirty cup storage.",
        "action": "Reject cup immediately; inspect HEPA filtration and positive air pressure.",
    },
    {
        "class_name": "eyelash",
        "category": "Biological Contaminant",
        "severity": "Critical",
        "description": "Human eyelash contamination inside the cup or along the sealing rim.",
        "root_cause": "Insufficient operator facial PPE compliance near open filling line.",
        "action": "Reject cup; audit operator PPE compliance (hairnets, face masks, protective eyewear).",
    },
    {
        "class_name": "foam",
        "category": "Abnormal Liquid Condition",
        "severity": "Low",
        "description": "Excessive surface aeration or froth on top of the yoghurt.",
        "root_cause": "High-speed nozzle turbulence, air entrapment in piping, or temperature fluctuation.",
        "action": "Hold batch sample; adjust filler nozzle back-pressure and product temperature.",
    },
    {
        "class_name": "hair",
        "category": "Biological Contaminant",
        "severity": "Critical",
        "description": "Human hair strand detected inside the yoghurt product or on the container edge.",
        "root_cause": "Hygiene protocol breach or loose head-covering near exposed cups.",
        "action": "Immediate line rejection; enforce strict hygiene and head-covering checks.",
    },
    {
        "class_name": "insect",
        "category": "Biological Contaminant",
        "severity": "Critical",
        "description": "Foreign insect contaminant present inside the open yoghurt cup.",
        "root_cause": "Breach in facility pest-control barriers, air curtains, or sanitation schedule.",
        "action": "Halt filling line immediately; quarantine batch and inspect pest-control barriers.",
    },
    {
        "class_name": "overfill",
        "category": "Incorrect Fill Level",
        "severity": "Medium",
        "description": "Product volume exceeds maximum fill threshold, risking lid-seal contamination and spillage.",
        "root_cause": "Filler dosing calibration drift, stuck valve, or elevated hopper pressure.",
        "action": "Reject overfilled unit; recalibrate volumetric piston/flow-meter dosing on filler head.",
    },
    {
        "class_name": "plasticparticle",
        "category": "Physical Contaminant",
        "severity": "Critical",
        "description": "Shaved plastic fragment or molding burr originating from cup molding or conveyor friction.",
        "root_cause": "Mechanical wear on cup denester, guide rails, or cutter blades.",
        "action": "Reject unit; inspect cup denester, guide rails, and cutter blades for wear.",
    },
    {
        "class_name": "residue",
        "category": "Surface / Rim Contamination",
        "severity": "Medium",
        "description": "Dried or smeared product residue on the cup rim or exterior wall that compromises heat sealing.",
        "root_cause": "Nozzle drip after filling cycle or splashing from high drop height.",
        "action": "Clean filler nozzle drip-guard; reject cup if sealing flange is contaminated.",
    },
    {
        "class_name": "underfill",
        "category": "Incorrect Fill Level",
        "severity": "Medium",
        "description": "Product volume falls below the required net-weight specification.",
        "root_cause": "Low hopper feed pressure, air pocket in dosing line, or shortened valve timing.",
        "action": "Divert to reject bin; check hopper feed pressure and dosing valve timing.",
    },
    {
        "class_name": "waterbubble",
        "category": "Abnormal Liquid Condition",
        "severity": "Low",
        "description": "Trapped air or moisture bubbles visible on or just beneath the yoghurt surface.",
        "root_cause": "Elevated filling shear rate or insufficient deaeration tank vacuum.",
        "action": "Monitor filling shear rate and deaeration tank vacuum levels.",
    },
    {
        "class_name": "waterlayer",
        "category": "Abnormal Liquid Condition",
        "severity": "Medium",
        "description": "Syneresis (whey/water separation) pooling on top of the yoghurt surface.",
        "root_cause": "Thermal abuse, mechanical agitation during transit, or stabilizer imbalance.",
        "action": "Hold batch for QA review; verify cold-chain storage temperature and stabilizer formulation.",
    },
]

# Optionally persist the knowledge base to disk for project deliverables
def save_knowledge_base(path: str = "defect_knowledge_base.json") -> None:
    Path(path).write_text(json.dumps(DEFECT_KB, indent=2), encoding="utf-8")


# ==============================================================================
# 2–7. EMBEDDINGS, FAISS VECTOR DB, SEMANTIC SEARCH & LLM SUMMARY
# ==============================================================================
class DairyFusionRAG:
    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.groq.com/openai/v1",
        llm_model: str = "llama-3.3-70b-versatile",
        embedding_model: str = "all-MiniLM-L6-v2",
    ):
        # 2. Load text embedding model
        self.embedder = SentenceTransformer(embedding_model)

        # Format KB entries into rich text chunks
        self.documents = [
            (
                f"Class: {item['class_name']} | Category: {item['category']} | "
                f"Severity: {item['severity']} | Description: {item['description']} | "
                f"Root Cause: {item['root_cause']} | Action: {item['action']}"
            )
            for item in DEFECT_KB
        ]

        # Generate embeddings & normalize for cosine similarity
        doc_embeddings = self.embedder.encode(self.documents, convert_to_numpy=True).astype("float32")
        faiss.normalize_L2(doc_embeddings)

        # 3. Store embeddings in FAISS vector database
        dim = doc_embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(doc_embeddings)

        # 7. Initialize LLM client (works with Groq, OpenAI, or Gemini OpenAI-compatible URL)
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.llm_model = llm_model

    def build_query(self, detections: list[dict]) -> str:
        """4. Construct a retrieval query from predicted defect classes & detection info."""
        unique_classes = sorted({d["class"] for d in detections})
        defect_classes = [c for c in unique_classes if c != "cup"]
        if not defect_classes:
            return "Normal intact yoghurt cup with no defects detected."
        return (
            f"Yoghurt cup quality inspection defects found: {', '.join(defect_classes)}. "
            "Retrieve defect category, severity, root cause, and corrective action."
        )

    def retrieve_context(self, query: str, top_k: int = 4) -> list[dict]:
        """5. Retrieve relevant defect descriptions using semantic similarity search."""
        query_emb = self.embedder.encode([query], convert_to_numpy=True).astype("float32")
        faiss.normalize_L2(query_emb)

        scores, indices = self.index.search(query_emb, min(top_k, len(self.documents)))
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx != -1:
                results.append({"score": round(float(score), 4), "text": self.documents[idx]})
        return results

    def generate_defect_summary(self, detections: list[dict], image_name: str = "uploaded_image.jpg") -> dict:
        """6–8. Combine retrieved context + image predictions and generate natural-language summary."""
        if not detections:
            return {
                "query": "",
                "retrieved": [],
                "summary": "No yoghurt cup or defect classes were detected above the confidence threshold.",
            }

        query = self.build_query(detections)
        top_k = min(5, max(2, len({d["class"] for d in detections}) + 1))
        retrieved = self.retrieve_context(query, top_k=top_k)

        retrieved_block = "\n".join(
            [f"- (similarity={r['score']}) {r['text']}" for r in retrieved]
        )
        detection_block = "\n".join(
            [
                f"- Class: {d['class']} | Confidence: {d['confidence']:.1%} | Bounding Box (xyxy): {d['bbox']}"
                for d in detections
            ]
        )

        prompt = f"""You are a Dairy Manufacturing Quality Assurance AI Assistant.
Analyze the YOLOv11 detection output below and generate a clear, factual inspection summary strictly grounded in the retrieved knowledge base. Do not invent defects or facts outside the provided context.

IMAGE: {image_name}

PREDICTED DETECTIONS:
{detection_block}

RETRIEVED DEFECT KNOWLEDGE BASE:
{retrieved_block}

Write a structured natural-language report with:
1. **Inspection Decision:** PASS / HOLD / REJECT (based strictly on highest defect severity)
2. **Detected Findings:** Plain-English explanation of what was detected and confidence levels
3. **Likely Root Causes:** Concise summary from the retrieved knowledge base
4. **Recommended Corrective Actions:** Actionable next steps for the production line"""

        response = self.client.chat.completions.create(
            model=self.llm_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )

        return {
            "query": query,
            "retrieved": retrieved,
            "summary": response.choices[0].message.content,
        }


# ==============================================================================
# QUICK STANDALONE TEST (Run: python rag_pipeline.py)
# ==============================================================================
if __name__ == "__main__":
    import os

    save_knowledge_base()
    print("Saved defect_knowledge_base.json")

    sample_detections = [
        {"class": "cup", "confidence": 0.99, "bbox": [120.5, 45.2, 510.8, 490.1]},
        {"class": "waterlayer", "confidence": 0.94, "bbox": [180.0, 140.2, 445.6, 260.0]},
        {"class": "hair", "confidence": 0.88, "bbox": [290.1, 210.4, 340.7, 305.9]},
    ]

    api_key = os.getenv("GROQ_API_KEY", "")
    if not api_key:
        print("Set GROQ_API_KEY environment variable to test the LLM call.")
    else:
        rag = DairyFusionRAG(api_key=api_key)
        output = rag.generate_defect_summary(sample_detections, image_name="test_cup_01.jpg")
        print("\n--- RETRIEVAL QUERY ---\n", output["query"])
        print("\n--- RETRIEVED CONTEXT ---")
        for r in output["retrieved"]:
            print(f"[{r['score']}] {r['text']}")
        print("\n--- LLM SUMMARY ---\n", output["summary"])

        