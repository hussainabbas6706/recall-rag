import { useEffect, useRef, useState } from 'react'
import './App.css'
import {
  API_BASE_URL,
  chatWithRecall,
  deleteConversation,
  getConversation,
  getHealth,
  getVaultSelection,
  ingestVault,
  listConversations,
  renameConversation,
  selectVaultFolder,
} from './api.js'

const ACTIVE_THREAD_PREFIX = 'recall.active_thread.v1:'

function loadActiveThreadId(vaultId) {
  if (!vaultId) {
    return null
  }
  try {
    return window.localStorage.getItem(`${ACTIVE_THREAD_PREFIX}${vaultId}`)
  } catch {
    return null
  }
}

function saveActiveThreadId(vaultId, conversationId) {
  if (!vaultId || !conversationId) {
    return
  }
  try {
    window.localStorage.setItem(`${ACTIVE_THREAD_PREFIX}${vaultId}`, conversationId)
  } catch {
    // Ignore storage quota or private-browsing errors cleanly.
  }
}

function clearActiveThreadId(vaultId) {
  if (!vaultId) {
    return
  }
  try {
    window.localStorage.removeItem(`${ACTIVE_THREAD_PREFIX}${vaultId}`)
  } catch {
    // Ignore storage errors cleanly.
  }
}

function buildVaultTree(entries) {
  const root = { children: [] }
  for (const entry of entries) {
    let parent = root
    const parts = entry.path.split('/')
    parts.forEach((name, index) => {
      const path = parts.slice(0, index + 1).join('/')
      let node = parent.children.find((child) => child.path === path)
      if (!node) {
        node = {
          name,
          path,
          kind: index === parts.length - 1 ? entry.kind : 'folder',
          children: [],
        }
        parent.children.push(node)
      }
      parent = node
    })
  }
  return root.children
}

function VaultTreeNodes({ nodes }) {
  return (
    <ul className="vault-tree">
      {nodes.map((node) => (
        <li key={node.path}>
          {node.kind === 'folder' ? (
            <details open>
              <summary>{node.name}</summary>
              {node.children.length > 0 && <VaultTreeNodes nodes={node.children} />}
            </details>
          ) : (
            <span className="vault-file" id={`vault-file-${encodeURIComponent(node.path)}`}>
              {node.name}
            </span>
          )}
        </li>
      ))}
    </ul>
  )
}

function ChatTurn({ message }) {
  const isUser = message.role === 'user'
  return (
    <article className={`chat-turn ${isUser ? 'chat-turn-user' : 'chat-turn-assistant'}`}>
      <div className="chat-turn-header">
        <p className="eyebrow">{isUser ? 'YOU' : 'RECALL'}</p>
        {!isUser && message.citations?.length > 0 && (
          <span className="grounded-badge">
            ✓ {message.citations.length} {message.citations.length === 1 ? 'source' : 'sources'} cited
          </span>
        )}
      </div>
      <p className={isUser ? 'chat-question-text' : 'answer-text'}>{message.content}</p>
      {!isUser && (
        <div className="citations">
          <h3>Sources & Evidence</h3>
          {message.citations?.length > 0 ? (
            <ol className="citation-list">
              {message.citations.map((citation) => (
                <li key={`${citation.reference}-${citation.source_path}-${citation.heading_path.join('/')}`}>
                  <span className="citation-reference">[{citation.reference}]</span>
                  <a
                    className="citation-link"
                    href={`#vault-file-${encodeURIComponent(citation.source_path)}`}
                  >
                    <span className="citation-path">{citation.source_path}</span>
                    <span className="citation-heading">
                      {citation.heading_path.length > 0
                        ? citation.heading_path.join(' › ')
                        : '(root section)'}
                    </span>
                  </a>
                </li>
              ))}
            </ol>
          ) : (
            <p className="panel-note">No source citations were returned for this answer.</p>
          )}
        </div>
      )}
    </article>
  )
}

function App() {
  const [health, setHealth] = useState({ status: 'checking', error: '' })
  const [healthCheckId, setHealthCheckId] = useState(0)
  const [vault, setVault] = useState({ status: 'checking', selection: null, error: '' })
  const [selectingVault, setSelectingVault] = useState(false)
  const [selectionError, setSelectionError] = useState('')
  const [ingestion, setIngestion] = useState({ status: 'idle', vaultId: null, result: null, error: '' })
  const [conversations, setConversations] = useState([])
  const [conversationsLoading, setConversationsLoading] = useState(false)
  const [threadLoading, setThreadLoading] = useState(false)
  const [activeConversationId, setActiveConversationId] = useState(null)
  const [editingConversationId, setEditingConversationId] = useState(null)
  const [editingTitle, setEditingTitle] = useState('')
  const [question, setQuestion] = useState('')
  const [chatStatus, setChatStatus] = useState('idle')
  const [chatError, setChatError] = useState('')
  const [messages, setMessages] = useState([])
  const transcriptEndRef = useRef(null)

  async function syncVaultConversations(vaultId, { signal, preferredId } = {}) {
    if (!vaultId) {
      setConversations([])
      setActiveConversationId(null)
      setMessages([])
      return
    }
    setConversationsLoading(true)
    try {
      const list = await listConversations(vaultId, { signal })
      if (signal?.aborted) {
        return
      }
      setConversations(list)
      const storedId = preferredId ?? loadActiveThreadId(vaultId)
      const target = list.find((item) => item.id === storedId) || list[0] || null
      if (!target) {
        clearActiveThreadId(vaultId)
        setActiveConversationId(null)
        setMessages([])
        return
      }
      const detail = await getConversation(vaultId, target.id, { signal })
      if (signal?.aborted) {
        return
      }
      setActiveConversationId(detail.id)
      setMessages(detail.messages || [])
      saveActiveThreadId(vaultId, detail.id)
    } catch (error) {
      if (error.name !== 'AbortError') {
        setChatError(error.message)
      }
    } finally {
      if (!signal?.aborted) {
        setConversationsLoading(false)
      }
    }
  }

  useEffect(() => {
    const controller = new AbortController()
    setHealth({ status: 'checking', error: '' })
    getHealth({ signal: controller.signal })
      .then((result) => setHealth({ status: 'connected', service: result.service, error: '' }))
      .catch((error) => {
        if (error.name !== 'AbortError') {
          setHealth({ status: 'unavailable', error: error.message })
        }
      })
    return () => controller.abort()
  }, [healthCheckId])

  useEffect(() => {
    const controller = new AbortController()
    setVault({ status: 'checking', selection: null, error: '' })
    getVaultSelection({ signal: controller.signal })
      .then((selection) => {
        setVault({ status: selection ? 'connected' : 'empty', selection, error: '' })
        if (selection) {
          syncVaultConversations(selection.vault_id, { signal: controller.signal })
        } else {
          setConversations([])
          setActiveConversationId(null)
          setMessages([])
        }
      })
      .catch((error) => {
        if (error.name !== 'AbortError') {
          setVault({ status: 'error', selection: null, error: error.message })
        }
      })
    return () => controller.abort()
  }, [])

  useEffect(() => {
    if (messages.length > 0) {
      transcriptEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' })
    }
  }, [messages.length, chatStatus])

  const statusMessage = {
    checking: 'Checking Recall API…',
    connected: `Connected to ${health.service || 'Recall API'}`,
    unavailable: 'Recall API is unavailable',
  }[health.status]
  const selectedVault = vault.selection
  const isIndexed =
    (ingestion.status === 'success' && ingestion.vaultId === selectedVault?.vault_id)
    || Boolean(selectedVault?.is_indexed)
  const busy = selectingVault || ingestion.status === 'loading' || chatStatus === 'loading' || threadLoading

  async function handleSelectVault() {
    setSelectingVault(true)
    setSelectionError('')
    try {
      const selection = await selectVaultFolder()
      if (!selection) {
        return
      }
      setVault({ status: 'connected', selection, error: '' })
      setIngestion({ status: 'idle', vaultId: null, result: null, error: '' })
      setEditingConversationId(null)
      setQuestion('')
      setChatStatus('idle')
      setChatError('')
      await syncVaultConversations(selection.vault_id)
    } catch (error) {
      setSelectionError(error.message)
    } finally {
      setSelectingVault(false)
    }
  }

  async function handleIngest() {
    if (!selectedVault) {
      return
    }
    setIngestion({ status: 'loading', vaultId: selectedVault.vault_id, result: null, error: '' })
    try {
      const result = await ingestVault(selectedVault.vault_id)
      setIngestion({ status: 'success', vaultId: selectedVault.vault_id, result, error: '' })
      setChatStatus('idle')
      setChatError('')
    } catch (error) {
      setIngestion({
        status: 'error',
        vaultId: selectedVault.vault_id,
        result: null,
        error: error.message,
      })
    }
  }

  function handleNewChat() {
    if (!selectedVault || busy) {
      return
    }
    clearActiveThreadId(selectedVault.vault_id)
    setActiveConversationId(null)
    setEditingConversationId(null)
    setMessages([])
    setChatStatus('idle')
    setChatError('')
  }

  async function handleSelectConversation(conversationId) {
    if (!selectedVault || busy || conversationId === activeConversationId) {
      return
    }
    setThreadLoading(true)
    setChatError('')
    setEditingConversationId(null)
    try {
      const detail = await getConversation(selectedVault.vault_id, conversationId)
      setActiveConversationId(detail.id)
      setMessages(detail.messages || [])
      saveActiveThreadId(selectedVault.vault_id, detail.id)
      setChatStatus('idle')
    } catch (error) {
      setChatStatus('error')
      setChatError(error.message)
    } finally {
      setThreadLoading(false)
    }
  }

  function handleStartRename(conversation) {
    setEditingConversationId(conversation.id)
    setEditingTitle(conversation.title)
  }

  function handleCancelRename() {
    setEditingConversationId(null)
    setEditingTitle('')
  }

  async function handleRenameSubmit(event, conversationId) {
    event.preventDefault()
    if (!selectedVault) {
      return
    }
    const cleanTitle = editingTitle.trim()
    if (!cleanTitle) {
      handleCancelRename()
      return
    }
    try {
      const updated = await renameConversation(selectedVault.vault_id, conversationId, cleanTitle)
      setConversations((current) =>
        current.map((item) => (item.id === conversationId ? updated : item)),
      )
      handleCancelRename()
    } catch (error) {
      setChatStatus('error')
      setChatError(error.message)
    }
  }

  async function handleDeleteConversation(conversationId) {
    if (!selectedVault || busy) {
      return
    }
    setChatError('')
    try {
      await deleteConversation(selectedVault.vault_id, conversationId)
      const remaining = conversations.filter((item) => item.id !== conversationId)
      setConversations(remaining)
      if (editingConversationId === conversationId) {
        handleCancelRename()
      }
      if (activeConversationId === conversationId) {
        if (remaining.length > 0) {
          const nextDetail = await getConversation(selectedVault.vault_id, remaining[0].id)
          setActiveConversationId(nextDetail.id)
          setMessages(nextDetail.messages || [])
          saveActiveThreadId(selectedVault.vault_id, nextDetail.id)
        } else {
          clearActiveThreadId(selectedVault.vault_id)
          setActiveConversationId(null)
          setMessages([])
        }
      }
    } catch (error) {
      setChatStatus('error')
      setChatError(error.message)
    }
  }

  async function submitChatQuestion() {
    const submittedQuestion = question.trim()
    if (!submittedQuestion) {
      setChatStatus('error')
      setChatError('Enter a question before sending.')
      return
    }
    if (!selectedVault || !isIndexed) {
      setChatStatus('error')
      setChatError('Select and index a vault before asking questions.')
      return
    }

    setChatStatus('loading')
    setChatError('')
    const history = activeConversationId
      ? []
      : messages.slice(-12).map(({ role, content }) => ({ role, content }))
    try {
      const result = await chatWithRecall(
        selectedVault.vault_id,
        submittedQuestion,
        history,
        activeConversationId,
      )
      const nextConversationId = result.conversation_id || activeConversationId
      setMessages((current) => [
        ...current,
        { role: 'user', content: submittedQuestion },
        { role: 'assistant', content: result.answer, citations: result.citations || [] },
      ])
      if (nextConversationId) {
        setActiveConversationId(nextConversationId)
        saveActiveThreadId(selectedVault.vault_id, nextConversationId)
      }
      setQuestion('')
      setChatStatus('idle')

      listConversations(selectedVault.vault_id)
        .then((updatedList) => setConversations(updatedList))
        .catch(() => {})
    } catch (error) {
      setChatStatus('error')
      setChatError(error.message)
    }
  }

  function handleChatSubmit(event) {
    event.preventDefault()
    if (!busy) {
      submitChatQuestion()
    }
  }

  function handleQuestionKeyDown(event) {
    if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent?.isComposing) {
      event.preventDefault()
      if (isIndexed && !busy) {
        submitChatQuestion()
      }
    }
  }

  const tree = selectedVault ? buildVaultTree(selectedVault.entries) : []
  const activeConversation = conversations.find((item) => item.id === activeConversationId) || null

  return (
    <main className="app-shell">
      <header className="topbar">
        <div className="topbar-left">
          <a className="brand" href="/" aria-label="Recall home">
            <span className="brand-mark" aria-hidden="true">R</span>
            <span>recall</span>
          </a>
          <span className="version-tag">v1.0</span>
        </div>
        <div className="topbar-right">
          <span className="pipeline-badge">
            <span className="badge-dot" aria-hidden="true" />
            Hybrid RAG (BM25 + Dense)
          </span>
          <span className="local-label">
            <span className="local-dot" aria-hidden="true" />
            Local workspace
          </span>
        </div>
      </header>

      <section className="welcome" aria-labelledby="welcome-title">
        <p className="eyebrow">YOUR PERSONAL OBSIDIAN ASSISTANT</p>
        <h1 id="welcome-title">Bring your notes back to mind.</h1>
        <p className="welcome-copy">
          Connect your local Markdown vault, index notes with Hybrid Search (BM25 + Dense Vectors),
          and ask questions with cross-encoder reranked, verifiable citations.
        </p>
      </section>

      <section className="workspace" aria-label="Recall workspace">
        <article className="panel backend-panel" aria-labelledby="backend-title">
          <div className="panel-heading">
            <div className="section-icon" aria-hidden="true">01</div>
            <div>
              <p className="eyebrow">CONNECTION</p>
              <h2 id="backend-title">Backend status</h2>
            </div>
          </div>
          <div className={`status-row status-${health.status}`} role="status" aria-live="polite">
            <span className="status-indicator" aria-hidden="true" />
            <span>{statusMessage}</span>
          </div>
          {health.status === 'unavailable' && (
            <p className="health-error">{health.error || 'Check that the backend is running.'}</p>
          )}
          <p className="panel-note">Recall API · <code>{API_BASE_URL}</code></p>
          <button
            className="button button-secondary health-retry"
            type="button"
            onClick={() => setHealthCheckId((current) => current + 1)}
            disabled={health.status === 'checking'}
          >
            {health.status === 'checking' ? 'Checking…' : 'Check again'}
          </button>
        </article>

        <article className="panel ingest-panel" aria-labelledby="vault-connect-title">
          <div className="panel-heading">
            <div className="section-icon" aria-hidden="true">02</div>
            <div>
              <p className="eyebrow">LOCAL VAULT</p>
              <h2 id="vault-connect-title">Connect a vault</h2>
            </div>
          </div>
          <p className="panel-copy">
            Choose a folder using the operating system’s folder dialog. Recall reads Markdown
            files from that folder; the source notes are never modified.
          </p>
          <button
            className="button button-secondary"
            type="button"
            onClick={handleSelectVault}
            disabled={busy || health.status !== 'connected'}
          >
            {selectingVault ? 'Choose a folder in the system dialog…' : 'Select Vault Folder'}
          </button>
          {selectedVault && (
            <div className="vault-connection" role="status">
              <span className="status-indicator" aria-hidden="true" />
              <span><strong>{selectedVault.name}</strong> · {isIndexed ? 'Indexed' : 'Connected — not indexed'}</span>
            </div>
          )}
          {vault.status === 'checking' && (
            <p className="feedback" role="status">Checking for an active vault selection…</p>
          )}
          {selectionError && <p className="feedback feedback-error" role="alert">{selectionError}</p>}
          {vault.status === 'error' && (
            <p className="feedback feedback-error" role="alert">{vault.error}</p>
          )}
          <p className="panel-note">
            Switching vaults starts a fresh isolated index; the previous Qdrant index is retained
            but is no longer used for this chat.
          </p>
        </article>

        <article className="panel ingest-panel" aria-labelledby="ingest-title">
          <div className="panel-heading">
            <div className="section-icon" aria-hidden="true">03</div>
            <div>
              <p className="eyebrow">INDEX SELECTED NOTES</p>
              <h2 id="ingest-title">Vault ingestion</h2>
            </div>
          </div>
          <p className="panel-copy">
            Index Markdown files from {selectedVault ? selectedVault.name : 'the selected vault'}.
            Chunk embeddings run locally on the CPU; the first run may download the model.
          </p>
          <button
            className="button button-secondary"
            type="button"
            onClick={handleIngest}
            disabled={!selectedVault || busy}
          >
            {ingestion.status === 'loading' ? 'Indexing vault…' : 'Ingest vault'}
          </button>
          {ingestion.status === 'error' && (
            <p className="feedback feedback-error" role="alert">{ingestion.error}</p>
          )}
          {ingestion.status === 'success' && (
            <div
              className={`feedback ${
                ingestion.result.status === 'partial' ? 'feedback-warning' : 'feedback-success'
              }`}
              role={ingestion.result.status === 'partial' ? 'alert' : 'status'}
            >
              <p>{ingestion.result.message}</p>
              <p>
                {ingestion.result.files_found} files discovered · {ingestion.result.files_indexed} new ·{' '}
                {ingestion.result.files_updated} updated · {ingestion.result.files_unchanged} unchanged ·{' '}
                {ingestion.result.files_deleted} deleted · {ingestion.result.chunks_indexed} chunks indexed
              </p>
              {ingestion.result.failures?.length > 0 && (
                <ul className="ingestion-failures">
                  {ingestion.result.failures.map((failure) => (
                    <li key={`${failure.source_path}-${failure.reason}`}>
                      <strong>{failure.source_path}:</strong> {failure.reason}
                    </li>
                  ))}
                </ul>
              )}
            </div>
          )}
        </article>

        <article className="panel vault-panel" aria-labelledby="vault-title">
          <div className="panel-heading">
            <div className="section-icon" aria-hidden="true">04</div>
            <div>
              <p className="eyebrow">SELECTED VAULT</p>
              <h2 id="vault-title">{selectedVault ? selectedVault.name : 'Vault files'}</h2>
            </div>
          </div>
          <p className="panel-copy">
            {selectedVault
              ? 'Folders and Markdown filenames only. Note contents are not returned by the listing.'
              : 'Select a folder to view its Markdown files.'}
          </p>
          {selectedVault && tree.length === 0 && (
            <p className="feedback" role="status">No folders or Markdown files were found.</p>
          )}
          {tree.length > 0 && (
            <div className="vault-tree-container" aria-label="Selected vault file tree">
              <VaultTreeNodes nodes={tree} />
            </div>
          )}
        </article>

        <article className="panel chat-panel" aria-labelledby="chat-title">
          <div className="panel-heading-row">
            <div className="panel-heading">
              <div className="section-icon" aria-hidden="true">05</div>
              <div>
                <p className="eyebrow">GROUNDED CONVERSATION</p>
                <h2 id="chat-title">
                  {activeConversation ? activeConversation.title : `Chat with ${selectedVault?.name || 'your vault'}`}
                </h2>
              </div>
            </div>
            {selectedVault && (
              <button
                className="button button-secondary button-compact"
                type="button"
                onClick={handleNewChat}
                disabled={busy || (!activeConversationId && messages.length === 0)}
              >
                + New chat
              </button>
            )}
          </div>
          <p className="panel-copy">
            Follow-up questions stay in the active thread and persist locally across refreshes and server restarts.
          </p>

          <div className="chat-workspace">
            <aside className="thread-sidebar" aria-label="Saved conversations">
              <div className="thread-sidebar-header">
                <span className="eyebrow">CONVERSATIONS</span>
                {selectedVault && (
                  <span className="thread-count">{conversations.length}</span>
                )}
              </div>
              {!selectedVault && (
                <p className="panel-note">Select a vault to view its saved chats.</p>
              )}
              {selectedVault && conversationsLoading && conversations.length === 0 && (
                <p className="panel-note">Loading conversations…</p>
              )}
              {selectedVault && !conversationsLoading && conversations.length === 0 && (
                <p className="panel-note">No saved chats yet. Ask a question to start one.</p>
              )}
              {selectedVault && conversations.length > 0 && (
                <ul className="thread-list">
                  {conversations.map((conversation) => {
                    const isActive = conversation.id === activeConversationId
                    const isEditing = conversation.id === editingConversationId
                    return (
                      <li
                        key={conversation.id}
                        className={`thread-item ${isActive ? 'thread-item-active' : ''}`}
                      >
                        {isEditing ? (
                          <form
                            className="thread-rename-form"
                            onSubmit={(event) => handleRenameSubmit(event, conversation.id)}
                          >
                            <input
                              type="text"
                              className="thread-rename-input"
                              value={editingTitle}
                              onChange={(event) => setEditingTitle(event.target.value)}
                              onKeyDown={(event) => {
                                if (event.key === 'Escape') {
                                  handleCancelRename()
                                }
                              }}
                              aria-label="Conversation title"
                              autoFocus
                            />
                            <div className="thread-rename-actions">
                              <button className="thread-action-btn" type="submit" title="Save title">
                                ✓
                              </button>
                              <button
                                className="thread-action-btn"
                                type="button"
                                onClick={handleCancelRename}
                                title="Cancel rename"
                              >
                                ✕
                              </button>
                            </div>
                          </form>
                        ) : (
                          <>
                            <button
                              type="button"
                              className="thread-select-btn"
                              onClick={() => handleSelectConversation(conversation.id)}
                              disabled={busy}
                              title={conversation.title}
                            >
                              <span className="thread-title">{conversation.title}</span>
                              <span className="thread-meta">
                                {conversation.message_count}{' '}
                                {conversation.message_count === 1 ? 'msg' : 'msgs'}
                              </span>
                            </button>
                            <div className="thread-actions">
                              <button
                                type="button"
                                className="thread-action-btn"
                                onClick={() => handleStartRename(conversation)}
                                disabled={busy}
                                aria-label={`Rename ${conversation.title}`}
                                title="Rename conversation"
                              >
                                ✎
                              </button>
                              <button
                                type="button"
                                className="thread-action-btn thread-delete-btn"
                                onClick={() => handleDeleteConversation(conversation.id)}
                                disabled={busy}
                                aria-label={`Delete ${conversation.title}`}
                                title="Delete conversation"
                              >
                                ×
                              </button>
                            </div>
                          </>
                        )}
                      </li>
                    )
                  })}
                </ul>
              )}
            </aside>

            <div className="chat-main">
              <div className="chat-transcript" aria-live="polite">
                {threadLoading ? (
                  <p className="feedback" role="status">Loading conversation…</p>
                ) : (
                  <>
                    {messages.map((message, index) => (
                      <ChatTurn key={message.id || `${message.role}-${index}`} message={message} />
                    ))}
                    {messages.length === 0 && (
                      <p className="panel-note">
                        {isIndexed
                          ? 'Ask a question to begin.'
                          : 'Select and ingest a vault before asking a question.'}
                      </p>
                    )}
                    {chatStatus === 'loading' && (
                      <p className="feedback" role="status">Searching this vault and generating an answer…</p>
                    )}
                    <div ref={transcriptEndRef} />
                  </>
                )}
              </div>

              <form className="chat-form" onSubmit={handleChatSubmit}>
                <label className="visually-hidden" htmlFor="question">Your question</label>
                <textarea
                  id="question"
                  className="question-input"
                  placeholder={
                    isIndexed
                      ? 'Ask a question… (Enter to send, Shift+Enter for new line)'
                      : 'Select and ingest a vault first'
                  }
                  rows="3"
                  value={question}
                  onChange={(event) => setQuestion(event.target.value)}
                  onKeyDown={handleQuestionKeyDown}
                  disabled={!isIndexed || busy}
                />
                <div className="chat-actions">
                  <span className="panel-note">
                    Enter to send · Shift+Enter for new line · Context sent to Gemini.
                  </span>
                  <button
                    className="button button-primary"
                    type="submit"
                    disabled={!isIndexed || busy}
                  >
                    {chatStatus === 'loading' ? 'Thinking…' : 'Send'}
                    {chatStatus !== 'loading' && <span aria-hidden="true">→</span>}
                  </button>
                </div>
              </form>
              {chatStatus === 'error' && (
                <p className="feedback feedback-error" role="alert">{chatError}</p>
              )}
            </div>
          </div>
        </article>
      </section>

      <footer className="footer">
        <div className="footer-left">
          <span>Recall v1.0 (Local Edition)</span>
          <span className="footer-sep">·</span>
          <span>BM25 + Dense Hybrid Search</span>
          <span className="footer-sep">·</span>
          <span>Cross-Encoder Reranking</span>
        </div>
        <span>Private by design · Runs locally</span>
      </footer>
    </main>
  )
}

export default App
