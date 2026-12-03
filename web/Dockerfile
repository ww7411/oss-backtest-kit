FROM python:3.12-slim
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user
ENV PATH=/home/user/.local/bin:$PATH
WORKDIR /home/user/app
COPY --chown=user requirements.txt /home/user/app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
COPY --chown=user app.py core.py /home/user/app/
COPY --chown=user .streamlit/config.toml /home/user/app/.streamlit/config.toml
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
