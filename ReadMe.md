Agente conversacional — Agentes Autónomos 2026/2027

Agente de terminal com LLM, ferramentas (pesquisa Web com Tavily), histórico de sessão, memória persistente entre sessões e RAG sobre documentos .txt. Todos os acessos aos modelos (chat e embeddings) são feitos pela gateway da unidade curricular.

Grupo G25: Diogo Teixeira 129840 Rodrigo Leal 129847

Requisitos
Python 3.10 ou superior (desenvolvido e testado com 3.14).
Acesso à gateway: rede do Iscte ou VPN, se necessário.
Chave da gateway e chave da API Tavily.
Instalação

unzip aa_project_group_G25.zip -d agente && cd agente
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt


Configuração

O ficheiro .env (na mesma pasta que agent.py) já vem preenchido na entrega. Variáveis:

Variável	        Descrição
OLLAMA_BASE_URL	    URL da gateway
OLLAMA_API_KEY	    Chave da gateway
OLLAMA_MODEL	    Modelo de conversação (qwen3:8b ou llama3.1:latest)
OLLAMA_EMBED_MODEL	Modelo de embeddings (nomic-embed-text:latest)
TAVILY_API_KEY	    Chave da API Tavily

Variáveis opcionais do ambiente :

AGENT_STORAGE_DIR — pasta onde o agente guarda tudo (por omissão ./agent_data).
AGENT_SESSION_ID — identificador da sessão (por omissão default).

Execução (terminal)

python agent.py

Comando	    Efeito
/ingest     <pasta>	Indexa os .txt da pasta (recursivo), substituindo o índice anterior
/reset	    Apaga o histórico da sessão e a memória de longo prazo; o índice é mantido
/sair	    Termina

Qualquer outro texto é enviado ao agente. Sessão diferente: AGENT_SESSION_ID=outra python agent.py

Utilização programática 

import agent
agent.ingest("/caminho/para/documentos")   # -> nº de ficheiros indexados
agent.answer("Olá!")                       # -> resposta (str)
agent.reset()                              # -> None

Onde ficam os dados (AGENT_STORAGE_DIR)
sessions/<SESSION_ID>/history.json   histórico da conversa (por sessão)
long_term_memory.json                factos sobre o utilizador (partilhados entre sessões)
index/                               índice vetorial: chunks.json, vectors.npy, meta.json

Funcionalidades
#	Funcionalidade	                    Implementação
1	Interface de terminal	            main()
2	LLM pela gateway	                ChatOllama com OLLAMA_BASE_URL
3	System prompt e salvaguardas	    SYSTEM_PROMPT, leaks_prompt, conteúdo externo delimitado
4	Ferramentas	                        web_search (Tavily) com fontes na resposta
5	Histórico de sessão	                history.json por SESSION_ID, janela de 20 mensagens
6	Memória persistente	                extração de factos por LLM em long_term_memory.json
7	Ingestão e indexação	            chunks de 800 caracteres (sobreposição 150), embeddings pela gateway, índice em NumPy/JSON
8	Recuperação e resposta	            top-4 por semelhança, limiar RAG_MIN_SCORE, citação de fontes

Testes

python -m unittest test_agent_offline -v   # sem gateway
python live_tests.py                       # com a gateway real

Limitações conhecidas
Índice recalculado por inteiro em cada /ingest; pesquisa exaustiva (adequada a poucos documentos).
Só ficheiros .txt.
A memória de longo prazo depende de o LLM extrair factos corretamente e é partilhada entre sessões.
Cada mensagem implica várias chamadas ao modelo (embedding, resposta e extração de factos).

Reprodutibilidade

Versões usadas no desenvolvimento (gerar no ambiente do grupo):

pip freeze | grep -iE '^(langchain-ollama|langchain-core|numpy|requests|python-dotenv)=='