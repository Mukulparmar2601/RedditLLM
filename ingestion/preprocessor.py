class TextPreprocessor:

    @staticmethod
    def clean_reddit_text(text):
        text = re.sub(r'http[s]?://\S+', '', text)
        text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)
        text = re.sub(r'\*{1,2}(.*?)\*{1,2}', r'\1', text)
        text = re.sub(r'~~(.*?)~~', r'\1', text)
        text = re.sub(r'^>\s?', '', text, flags=re.MULTILINE)
        text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)
        text = re.sub(r'(?:edit|Edit|EDIT)\s*\d*\s*:.*$', '', text,
                       flags=re.MULTILINE | re.DOTALL)
        text = re.sub(r'(?:TL;?DR|tl;?dr)\s*:?\s*', '', text)
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = re.sub(r' {2,}', ' ', text)
        return text.strip()

    @staticmethod
    def extract_code_blocks(text):
        code_blocks = []
        def replace_code(match):
            code_blocks.append(match.group(1))
            return "[CODE_BLOCK]"
        text = re.sub(r'```[\w]*\n?(.*?)```', replace_code, text, flags=re.DOTALL)
        return text, code_blocks

    @staticmethod
    def chunk_text(text, chunk_size=500, overlap=50):
        if len(text) <= chunk_size:
            return [text]
        paragraphs = text.split('\n\n')
        chunks = []
        current_chunk = ""
        for para in paragraphs:
            if len(current_chunk) + len(para) > chunk_size and current_chunk:
                chunks.append(current_chunk.strip())
                current_chunk = current_chunk[-overlap:] + "\n\n" + para
            else:
                current_chunk += "\n\n" + para if current_chunk else para
        if current_chunk.strip():
            chunks.append(current_chunk.strip())
        return chunks

    def process_answers(self, raw_answers):
        processed = []
        for answer in raw_answers:
            cleaned = self.clean_reddit_text(answer['text'])
            if len(cleaned) < 30:
                continue

            text_without_code, code_blocks = self.extract_code_blocks(cleaned)
            text_chunks = self.chunk_text(text_without_code)

            for i, chunk in enumerate(text_chunks):
                if chunk.strip() and chunk.strip() != "[CODE_BLOCK]":
                    processed.append({
                        "text": chunk,
                        "metadata": {
                            "source_url": answer.get('url', ''),
                            "subreddit": answer.get('subreddit', ''),
                            "score": answer.get('score', 0),
                            "post_title": answer.get('post_title', ''),
                            "is_code": False,
                            "chunk_index": i,
                            "comment_id": answer.get('comment_id', '')
                        }
                    })

            for j, code in enumerate(code_blocks):
                if code.strip():
                    processed.append({
                        "text": code,
                        "metadata": {
                            "source_url": answer.get('url', ''),
                            "subreddit": answer.get('subreddit', ''),
                            "score": answer.get('score', 0),
                            "post_title": answer.get('post_title', ''),
                            "is_code": True,
                            "chunk_index": j,
                            "comment_id": answer.get('comment_id', '')
                        }
                    })

        logger.info("Processed {} raw answers → {} chunks", len(raw_answers), len(processed))
        return processed