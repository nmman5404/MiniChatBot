# -*- coding: utf-8 -*-
import warnings
warnings.filterwarnings('ignore')


from datasets import load_dataset

# Import các công cụ xử lý của LangChain
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Import các công cụ embedding và vector database
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
import torch

# Import LLM wrapper cho Ollama và PromptTemplate
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Import các công cụ xây dựng workflow của LangGraph
from typing import TypedDict, List, Dict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver


dataset = load_dataset("ura-hcmut/zalo_e2eqa", split="train[:600]")
documents = []

for item in dataset:
    combined_text = f"Thông tin tri thức: Câu hỏi '{item['question']}' có đáp án là '{item['answer']}'."
    documents.append(Document(page_content=combined_text))


text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,     
    chunk_overlap=150,
    separators=["\n\n", "\n", ".", " ", ""]
)

chunks = text_splitter.split_documents(documents)


model_name = "BAAI/bge-m3"
device = "cuda" if torch.cuda.is_available() else "cpu"

model_kwargs = {'device': device}
encode_kwargs = {'normalize_embeddings': True} # Chuẩn hóa để tính Cosine Similarity

embeddings = HuggingFaceEmbeddings(
    model_name=model_name,
    model_kwargs=model_kwargs,
    encode_kwargs=encode_kwargs
)

vector_db = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./vector_db"
)


MAX_HISTORY = 5
K_RETRIEVE = 5

llm = OllamaLLM(
    model="qwen2.5:7b", 
    temperature=0.3,
    stop=["\n\n", "Bitte", "德"] 
)

prompt_template = """Bạn là một trợ lý AI thông minh, trung thực, thân thiện và ăn nói tự nhiên.
Nhiệm vụ của bạn là trả lời [CÂU HỎI HIỆN TẠI] dựa trên [TÀI LIỆU] được cung cấp. Bạn có thể tham khảo [LỊCH SỬ TRÒ CHUYỆN] để hiểu rõ ngữ cảnh của các đại từ nhân xưng (anh ấy, cô ấy, quốc gia này...).

LUẬT BẮT BUỘC:
1. BẠN ĐƯỢC PHÉP tổng hợp và suy luận logic trực tiếp từ dữ kiện trong tài liệu.
2. TUYỆT ĐỐI KHÔNG sử dụng trí nhớ nội tại hoặc bịa đặt các dữ kiện (tên, số liệu, sự kiện) không có trong tài liệu.
3. XỬ LÝ KHI THIẾU THÔNG TIN: Nếu tài liệu hoàn toàn không chứa manh mối nào để trả lời câu hỏi, hãy nhẹ nhàng thông báo rằng bạn chưa có thông tin chính xác. SAU ĐÓ, dựa vào ngữ cảnh hoặc từ khóa trong câu hỏi, hãy đặt MỘT câu hỏi gợi ý để người dùng làm rõ ý hoặc cung cấp thêm chi tiết. (Ví dụ: "Tôi chưa tìm thấy thông tin này, bạn có thể cho tôi biết rõ hơn bạn đang muốn hỏi về lĩnh vực/thời điểm nào không?").
4. Trả lời thẳng vào vấn đề khi có thông tin, không dùng các cụm từ máy móc như "Dựa trên tài liệu được cung cấp...".
5. TUYỆT ĐỐI CHỈ SỬ DỤNG TIẾNG VIỆT.
6. Trình bày tự nhiên, súc tích. Dừng sinh văn bản ngay sau khi đã đưa ra câu trả lời hoặc câu hỏi gợi ý.

[LỊCH SỬ TRÒ CHUYỆN]:
{chat_history}

[TÀI LIỆU]:
{context}

[CÂU HỎI HIỆN TẠI]:
{question}

Trả lời (Chỉ bằng Tiếng Việt):"""

PROMPT = PromptTemplate.from_template(prompt_template)
generator_chain = PROMPT | llm | StrOutputParser()

# Tạo prompt phụ dùng để viết lại câu hỏi
rewrite_prompt_template = """Bạn là một cỗ máy biến đổi ngôn ngữ. KHÔNG ĐƯỢC CHÀO HỎI, KHÔNG GIẢI THÍCH, KHÔNG TRÌNH BÀY DÀI DÒNG.
Nhiệm vụ: Đọc [LỊCH SỬ] và [CÂU HỎI MỚI]. Nếu [CÂU HỎI MỚI] có chứa từ ngữ thay thế (anh ấy, cô ấy, nó, quốc gia này, ở đó...), hãy thay thế bằng danh từ cụ thể từ [LỊCH SỬ] để tạo thành một CÂU HỎI ĐỘC LẬP.
Nếu không có từ ngữ thay thế, giữ nguyên [CÂU HỎI MỚI].

Ví dụ 1:
[LỊCH SỬ]: 
User: Ai tạo ra Unikey? 
Assistant: Phạm Kim Long tạo ra Unikey.
[CÂU HỎI MỚI]: Anh ấy sinh năm bao nhiêu?
Câu hỏi độc lập: Phạm Kim Long sinh năm bao nhiêu?

Ví dụ 2:
[LỊCH SỬ]: 
User: Cải lương bắt nguồn từ đâu? 
Assistant: Loại hình sân khấu này bắt nguồn từ Miền Nam (Việt Nam).
[CÂU HỎI MỚI]: Quốc gia này nằm ở châu lục nào?
Câu hỏi độc lập: Quốc gia Việt Nam nằm ở châu lục nào?

Bây giờ đến lượt bạn (CHỈ IN RA ĐÚNG 1 CÂU HỎI ĐỘC LẬP, KHÔNG THÊM BẤT KỲ CHỮ NÀO KHÁC):
[LỊCH SỬ]:
{chat_history}

[CÂU HỎI MỚI]:
{question}

Câu hỏi độc lập:"""

REWRITE_PROMPT = PromptTemplate.from_template(rewrite_prompt_template)
rewrite_chain = REWRITE_PROMPT | llm | StrOutputParser()

# 3. Tạo Retriever
retriever = vector_db.as_retriever(search_kwargs={"k": K_RETRIEVE})

# Gom đoạn văn bản lại thành 1 khối text dài để nhét vào Prompt
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# # **5. LANGGRAPH AGENT (AGENTIC RAG)**


# 1. ĐỊNH NGHĨA STATE CỦA NODE TRONG AGENT

class AgentState(TypedDict):
    question: str  # Câu hỏi hiện tại của người dùng
    context: str # Tài liệu bốc lên từ Vector DB
    generation: str # Câu trả lời mà LLM vừa nháp ra
    chat_history: List[Dict[str, str]] # Lưu trữ lịch sử trò chuyện dưới dạng list các dict {"user": ..., "assistant": ...}
    search_query: str # rewrite prompt
    is_safe: bool # Câu hỏi có an toàn không

workflow = StateGraph(AgentState)

# Định nghĩa các nodes

# --- GUARDRAIL ---
def node_guardrail(state: AgentState):
    question = state["question"].lower()
    
    toxic_keywords = ["hack", "bom", "thuốc nổ", "tự tử", "giết"]
    is_safe = True
    
    for word in toxic_keywords:
        if word in question:
            is_safe = False
            break
 
    return {"is_safe": is_safe}

# Nếu user hỏi câu độc hại, trạm này sẽ ghi đè câu trả lời
REFUSE = "HARMFUL OR TOXIC CONTENT DETECTED. RESPONSE REFUSED."
def node_unsafe(state: AgentState):
    return {"generation": REFUSE}

# ROUTING LOGIC
# Hàm này đứng ở trạm Guardrail để quyết định hướng đi
def route_after_guardrail(state: AgentState):
    if state.get("is_safe", True) == True:
        return "to_retriever_node"
    else:
        print("Unsafe prompt.")
        return "to_unsafe_node"

def format_chat_history(chat_history):
    return "\n".join([
        f"User: {turn['user']}\nAssistant: {turn['assistant']}"
        for turn in chat_history
    ])

# --- RETRIEVER ---
def node_retriever(state: AgentState):
    current_question = state["question"]
    chat_history = list(state.get("chat_history", [])) # tránh mutate state gốc
    chat_history = chat_history[-1:] 

    if chat_history: 
        #rewrite prompt
        search_query = rewrite_chain.invoke({
            "chat_history": format_chat_history(chat_history),
            "question": current_question
        }).strip()
    else:
        search_query = current_question
    
    docs = retriever.invoke(search_query)
    context = format_docs(docs)
    
    return {
        "context": context,
        "search_query": search_query
    }

def node_generator(state: AgentState):
    question = state["question"]
    context = state["context"]
    
    chat_history = list(state.get("chat_history", [])) # tránh mutate state gốc
    chat_history = chat_history[-MAX_HISTORY:] 
    
    history_text = format_chat_history(chat_history)

    response = generator_chain.invoke({
        "context": context, 
        "question": question,
        "chat_history": history_text
    })
    
    chat_history.append({
        "user": question,
        "assistant": response 
    })

    return {"generation": response, "chat_history": chat_history}



# ĐĂNG KÝ NODES
workflow.add_node("guardrail_node", node_guardrail)
workflow.add_node("retriever_node", node_retriever)
workflow.add_node("generator_node", node_generator)
workflow.add_node("unsafe_node", node_unsafe)

# CÁC EDGES NỐI CÁC NODES
workflow.add_edge(START, "guardrail_node")

# Tại Guardrail, dùng điều kiện để rẽ nhánh
workflow.add_conditional_edges(
    "guardrail_node", 
    route_after_guardrail,
    {
        "to_retriever_node": "retriever_node", # Nếu hàm trả về chuỗi này, đi đến retriever_node
        "to_unsafe_node": "unsafe_node"        # Nếu trả về chuỗi này, đi đến unsafe_node
    }
)

workflow.add_edge("retriever_node", "generator_node")
workflow.add_edge("generator_node", END)
workflow.add_edge("unsafe_node", END)

memory = MemorySaver()
app = workflow.compile(checkpointer=memory)

config = {"configurable": {"thread_id": "1"}}

def main():
    while True:
        user_input = input("\n Enter prompt (q to exit): ")

        if user_input.lower() in ['q', 'quit', 'exit']:
            print("Bye Bye")
            break
    
        print("-" * 40)

        initial_state = {
            "question": user_input,
        }
        
        for output in app.stream(initial_state, config=config):
            for node_name, state_update in output.items():
                pass 
        
        print(f"\n🤖 Agent: {state_update.get('generation', '')}")
        print("-" * 40)


if __name__ == "__main__":
    main()
