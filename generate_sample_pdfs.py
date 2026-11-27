from pathlib import Path
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas


def create_pdf(filename: str, title: str, lines: list):
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(filename, pagesize=letter)
    width, height = letter

    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, height - 50, title)

    c.setFont("Helvetica", 11)
    y = height - 80
    for line in lines:
        if line.startswith("## "):
            c.setFont("Helvetica-Bold", 13)
            y -= 15
            c.drawString(50, y, line[3:])
            c.setFont("Helvetica", 11)
        elif line == "":
            y -= 8
        else:
            c.drawString(60, y, line)
        y -= 16
        if y < 50:
            c.showPage()
            c.setFont("Helvetica", 11)
            y = height - 50

    c.save()
    print(f"Generated sample PDF: {filename}")


def generate_all_samples():
    data_dir = Path("sample_data")

    john_lines = [
        "Email: john.doe@example.com | Phone: +1-555-0101 | Location: San Francisco, CA",
        "",
        "## Professional Summary",
        "Senior Backend Engineer with 7 years of experience in distributed systems, high-throughput microservices, and cloud architecture.",
        "",
        "## Technical Skills",
        "- Programming Languages: Python, Go, Java, SQL",
        "- Frameworks & Tools: FastAPI, Docker, Kubernetes, Kafka, Redis, PostgreSQL",
        "- Cloud: AWS (ECS, Lambda, S3, DynamoDB), GCP",
        "",
        "## Work Experience",
        "Senior Software Engineer - CloudScale Systems (2021 - Present)",
        "- Designed and maintained an event-driven payment processing pipeline handling 15,000 requests/second using Kafka and Go.",
        "- Migrated legacy monolithic architecture to Kubernetes microservices, reducing deployment latency by 60%.",
        "- Implemented caching strategy with Redis cluster resulting in a 40% reduction in database load.",
        "",
        "Backend Developer - DataPulse Inc (2018 - 2021)",
        "- Developed RESTful APIs in Python FastAPI for customer analytics dashboards.",
        "- Optimized PostgreSQL queries and database schemas, improving P99 latency by 35%.",
        "",
        "## Education",
        "Bachelor of Science in Computer Science - University of California, Berkeley (2014 - 2018)"
    ]

    jane_lines = [
        "Email: jane.smith@example.com | Phone: +1-555-0202 | Location: New York, NY",
        "",
        "## Professional Summary",
        "Lead Machine Learning & NLP Engineer with 6 years of expertise in Generative AI, LLM fine-tuning, RAG architectures, and PyTorch.",
        "",
        "## Technical Skills",
        "- Programming Languages: Python, C++, SQL",
        "- ML & NLP: PyTorch, HuggingFace, LangChain, LangGraph, vLLM, DeepSpeed",
        "- Vector Databases & Storage: ChromaDB, FAISS, Pinecone, Milvus",
        "- Cloud & MLOps: AWS SageMaker, MLflow, Docker, Ray",
        "",
        "## Work Experience",
        "Staff AI Engineer - NeuroTech AI (2022 - Present)",
        "- Architected enterprise enterprise RAG systems with LangGraph and hybrid search, serving 2M daily queries with sub-200ms latency.",
        "- Fine-tuned Llama 3 8B and Mistral models using LoRA/QLoRA for domain-specific contract analysis, achieving 94% accuracy.",
        "- Built automated LLM evaluation pipelines using Ragas evaluating faithfulness and relevancy.",
        "",
        "Machine Learning Engineer - Cortex Labs (2019 - 2022)",
        "- Trained and deployed BERT-based sentiment classification models processing 50M social media comments weekly.",
        "- Optimized inference speed by 3x using ONNX Runtime and TensorRT quantization.",
        "",
        "## Education",
        "Master of Science in Artificial Intelligence - Columbia University (2017 - 2019)",
        "Bachelor of Science in Electrical Engineering - MIT (2013 - 2017)"
    ]

    create_pdf(str(data_dir / "resume_john_doe.pdf"), "John Doe - Senior Backend Engineer", john_lines)
    create_pdf(str(data_dir / "resume_jane_smith.pdf"), "Jane Smith - Lead ML & NLP Engineer", jane_lines)


if __name__ == "__main__":
    generate_all_samples()
