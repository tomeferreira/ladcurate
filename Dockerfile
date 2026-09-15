# ---------- Stage 1: build the card-builder ----------
FROM node:20-slim AS card-builder
WORKDIR /build

COPY src/curatedata/documentation/card-builder/package*.json ./
RUN npm ci

COPY src/curatedata/documentation/card-builder/ ./
RUN npm run build

# ---------- Stage 2: the Python/Streamlit app ----------
FROM python:3.12-slim AS app
WORKDIR /app

COPY --from=card-builder /usr/local /usr/local

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY .streamlit/ ./.streamlit/
COPY --from=card-builder /build/node_modules ./src/curatedata/documentation/card-builder/node_modules
COPY --from=card-builder /build/dist ./src/curatedata/documentation/card-builder/dist

EXPOSE 8501

CMD ["sh", "-c", "python -m streamlit run src/curatedata/app/app.py --server.port=${PORT:-8501} --server.address=0.0.0.0 --server.headless=true"]