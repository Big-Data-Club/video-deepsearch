from llama_cpp import Llama
from llama_cpp.llama_chat_format import Llava15ChatHandler
import base64

class VLMEngine:
    def __init__(self, model_path, mmproj_path, n_gpu_layers=-1, n_ctx=2048):
        print("Đang nạp PaddleOCR-VL-1.6 GGUF lên GPU...")
        chat_handler = Llava15ChatHandler(clip_model_path=mmproj_path, verbose=False)
        self.llm = Llama(
            model_path=model_path,
            chat_handler=chat_handler,
            n_gpu_layers=n_gpu_layers,
            n_ctx=n_ctx,
            verbose=False
        )
        print("Đã nạp xong Model!")

    def _image_to_base64(self, image_path):
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')

    def extract_text(self, image_path, prompt="OCR:"):
        base64_image = self._image_to_base64(image_path)
        
        # Đảm bảo dùng đúng prompt trigger 'OCR:' theo tài liệu Hugging Face
        user_prompt = prompt.strip() if prompt else "OCR:"
        
        response = self.llm.create_chat_completion(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}},
                        {"type": "text", "text": user_prompt}
                    ]
                }
            ],
            max_tokens=256,
            temperature=0.0  # Chuẩn hãng khuyến nghị: --temp 0
        )
        
        return response["choices"][0]["message"]["content"].strip()