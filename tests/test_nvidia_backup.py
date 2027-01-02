"""Groq first for live voice, NVIDIA behind it; a used-up NVIDIA key hands the work back to Groq."""
import os
import subprocess
import sys

import app.config as c
from app.services import key_pool, llm_client as L


def test_nvidia_backs_up_voice_and_hands_back(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY","g1"); monkeypatch.delenv("NVIDIA_API_KEY",raising=False); monkeypatch.setenv("NVIDIA_NEMOTRON_API_KEY","n1")
    for i in range(2,21): monkeypatch.delenv(f"GROQ_API_KEY_{i}",raising=False)
    monkeypatch.setattr(c,"LLM_PROVIDER","groq"); monkeypatch.setattr(c,"LLM_FALLBACK_PROVIDER","nvidia"); monkeypatch.setattr(c,"LLM_API_KEY","g1"); monkeypatch.setattr(c,"LLM_BASE_URL",c._PROVIDERS["groq"]["base_url"])
    monkeypatch.setenv("LLM_CHAT_PROVIDER","secondary"); monkeypatch.delenv("LLM_FALLBACK_MODEL",raising=False)
    key_pool.reset()
    order=lambda f: [t["key"] for t in L._targets(f)]
    try:
        assert order("voice_front")==["g1","n1"] and order("chat")[0]=="n1" and "g1" in order("chat")
        key_pool.cool(L._limit_scope("voice_front"),"g1",600)
        assert order("voice_front")[0]=="n1" and L.seconds_until_available("voice_front")==0
        key_pool.cool(c._PROVIDERS["nvidia"]["base_url"],"n1",600)  # its limit can end early
        assert order("chat")[0]=="g1" and L.seconds_until_available("voice_front")>500
    finally: key_pool.reset()


def test_the_server_starts_with_chat_on_nvidia():
    """The start-up check once refused this setting and the whole backend stayed down."""
    env={**os.environ,"GROQ_API_KEY":"g1","NVIDIA_NEMOTRON_API_KEY":"n1","LLM_API_KEY":"","LLM_PROVIDER":"groq","LLM_SECONDARY_PROVIDER":"nvidia","LLM_CHAT_PROVIDER":"secondary","LLM_ASSISTANT_PROVIDER":"secondary"}
    r=subprocess.run([sys.executable,"-c","import app.services.llm_client"],env=env,capture_output=True,text=True,timeout=90)
    assert r.returncode==0,r.stderr[-400:]
