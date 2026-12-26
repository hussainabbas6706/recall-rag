import { useEffect, useRef, useState } from 'react'
import './App.css'
import {
  deleteConversation,
  getConversation,
  getHealth,
  getModels,
  getVaultSelection,
  ingestVault,
  listConversations,
  renameConversation,
  selectVaultFolder,
  streamChatWithRecall,
} from './api.js'

const ACTIVE_THREAD_PREFIX = 'recall.active_thread.v1:'
const THEME_STORAGE_KEY = 'recall.theme.v1'
const MODEL_STORAGE_KEY = 'recall.model.v1'

function loadStoredModelId() {
  try {
    return window.localStorage.getItem(MODEL_STORAGE_KEY)
  } catch {
    return null
  }
}

function saveStoredModelId(modelId) {
  try {
    if (modelId) {
      window.localStorage.setItem(MODEL_STORAGE_KEY, modelId)
    }
  } catch {
    // Ignore storage errors cleanly.
  }
}

const STEP_LABELS = {
  contextualize: 'Resolving follow-up context…',
  retrieve: 'Searching your vault…',
  rerank: 'Reranking top passages…',
  generate: 'Writing grounded answer…',
}

const ROUTE_LABELS = {
  hybrid: 'Hybrid',
  vector: 'Dense',
  scoped: 'Scoped',
}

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

function loadInitialTheme() {
  try {
    const saved = window.localStorage.getItem(THEME_STORAGE_KEY)
    return saved === 'light' ? 'light' : 'dark'
  } catch {
    return 'dark'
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

function getFileBasename(sourcePath) {
  const parts = sourcePath.split('/')
  return parts[parts.length - 1] || sourcePath
}

function getEvidenceForMessage(message) {
  const evidence = message?.metadata?.evidence || []
  if (evidence.length > 0) {
    return evidence
  }
  return (message?.citations || []).map((citation) => ({
    reference: citation.reference,
    source_path: citation.source_path,
    heading_path: citation.heading_path || [],
    score: null,
    excerpt: '',
  }))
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

function renderAnswerContent(content, citations, messageId, onInspectCitation) {
  if (!content) {
    return null
  }
  const validRefs = new Set((citations || []).map((citation) => citation.reference))
  if (validRefs.size === 0) {
    return content
  }

  return content.split(/(\[\d+\])/g).map((part, index) => {
    const match = part.match(/^\[(\d+)\]$/)
    if (!match) {
      return part
    }
    const refNumber = Number(match[1])
    if (!validRefs.has(refNumber)) {
      return part
    }
    return (
      <button
        key={`${messageId}-ref-${refNumber}-${index}`}
        type="button"
        className="inline-citation-chip"
        onClick={() => onInspectCitation(messageId, refNumber)}
        title={`Inspect source [${refNumber}]`}
      >
        {refNumber}
      </button>
    )
  })
}

function ChatTurn({
  message,
  previousUserQuery,
  activeStep,
  isEvidenceSelected,
  focusedRef,
  onInspectCitation,
}) {
  if (message.role === 'user') {
    return (
      <div className="turn-user-row">
        <div className="user-pill">{message.content}</div>
      </div>
    )
  }

  const citations = message.citations || []
  const route = message.metadata?.route || null
  const retrievalQuery = message.metadata?.retrieval_query || null
  const showRewrittenQuery =
    retrievalQuery
    && previousUserQuery
    && retrievalQuery.trim().toLowerCase() !== previousUserQuery.trim().toLowerCase()
  const stepLabel = message.streaming
    ? STEP_LABELS[activeStep] || (message.content ? 'Writing grounded answer…' : 'Starting…')
    : null

  return (
    <article className="turn-assistant">
      {message.streaming && (
        <div className="stream-status-line" role="status" aria-live="polite">
          <span className="stream-pulse" aria-hidden="true" />
          <span>{stepLabel}</span>
        </div>
      )}

      {showRewrittenQuery && (
        <p className="rewritten-query-note" title="Standalone query used for retrieval">
          Searched: <span>“{retrievalQuery}”</span>
        </p>
      )}

      {(message.content || !message.streaming) && (
        <div className="assistant-prose">
          {renderAnswerContent(message.content, citations, message.id, onInspectCitation)}
          {message.streaming && message.content && (
            <span className="stream-cursor" aria-hidden="true" />
          )}
        </div>
      )}

      {!message.streaming && (
        <div className="assistant-footer">
          {citations.length > 0 ? (
            <div className="source-chip-row">
              {citations.map((citation) => {
                const isSelected = isEvidenceSelected && focusedRef === citation.reference
                const heading =
                  citation.heading_path?.length > 0
                    ? citation.heading_path[citation.heading_path.length - 1]
                    : null
                return (
                  <button
                    key={`${message.id}-chip-${citation.reference}`}
                    type="button"
                    className={`source-chip ${isSelected ? 'source-chip-active' : ''}`}
                    onClick={() => onInspectCitation(message.id, citation.reference)}
                    title={`${citation.source_path}${heading ? ` › ${heading}` : ''}`}
                  >
                    <span className="source-chip-ref">[{citation.reference}]</span>
                    <span className="source-chip-name">{getFileBasename(citation.source_path)}</span>
                    {heading && <span className="source-chip-heading">› {heading}</span>}
                  </button>
                )
              })}
            </div>
          ) : (
            <span className="meta-muted">No vault sources cited</span>
          )}

          {route && (
            <span className="route-meta">
              {ROUTE_LABELS[route] || route}
              {citations.length > 0
                ? ` · ${citations.length} ${citations.length === 1 ? 'source' : 'sources'}`
                : ''}
            </span>
          )}
        </div>
      )}
    </article>
  )
}

function EvidenceDrawer({
  open,
  message,
  focusedRef,
  onSelectRef,
  onClose,
}) {
  const cardRefs = useRef({})

  useEffect(() => {
    if (open && focusedRef != null && cardRefs.current[focusedRef]) {
      cardRefs.current[focusedRef].scrollIntoView({ behavior: 'smooth', block: 'nearest' })
    }
  }, [open, focusedRef, message?.id])

  if (!open) {
    return null
  }

  const evidenceItems = message ? getEvidenceForMessage(message) : []
  const route = message?.metadata?.route || null
  const retrievalQuery = message?.metadata?.retrieval_query || null

  return (
    <aside className="evidence-drawer" aria-label="Sources and evidence">
      <div className="drawer-header">
        <div className="drawer-title-group">
          <h2>Evidence ({evidenceItems.length})</h2>
          {route && <span className="route-badge">{ROUTE_LABELS[route] || route}</span>}
        </div>
        <button
          type="button"
          className="icon-btn"
          onClick={onClose}
          aria-label="Close evidence drawer"
          title="Close"
        >
          ×
        </button>
      </div>

      {retrievalQuery && (
        <div className="drawer-query-box">
          <span className="eyebrow">RETRIEVAL QUERY</span>
          <p>{retrievalQuery}</p>
        </div>
      )}

      <div className="drawer-body">
        {evidenceItems.length === 0 ? (
          <p className="empty-hint">
            Select a cited answer or click any <code>[1]</code> badge to inspect matching note
            excerpts.
          </p>
        ) : (
          evidenceItems.map((item) => {
            const isFocused = focusedRef === item.reference
            return (
              <div
                key={`evidence-${item.reference}-${item.source_path}`}
                ref={(node) => {
                  if (node) {
                    cardRefs.current[item.reference] = node
                  }
                }}
                className={`evidence-card ${isFocused ? 'evidence-card-active' : ''}`}
                onClick={() => onSelectRef(item.reference)}
              >
                <div className="evidence-card-top">
                  <span className="evidence-ref">[{item.reference}]</span>
                  {item.score !== null && item.score !== undefined && (
                    <span className="score-pill">{Number(item.score).toFixed(2)}</span>
                  )}
                </div>
                <div className="evidence-source-path">{item.source_path}</div>
                <div className="evidence-heading-path">
                  {item.heading_path?.length > 0 ? item.heading_path.join(' › ') : '(root section)'}
                </div>
                {item.excerpt ? (
                  <blockquote className="evidence-excerpt">{item.excerpt}</blockquote>
                ) : (
                  <p className="evidence-no-excerpt">
                    Saved before excerpt capture; new answers include full snippet previews.
                  </p>
                )}
              </div>
            )
          })
        )}
      </div>
    </aside>
  )
}

function App() {
  const [theme, setTheme] = useState(loadInitialTheme)
  const [sidebarOpen, setSidebarOpen] = useState(() =>
    typeof window !== 'undefined' ? window.innerWidth > 900 : true,
  )
  const [vaultFilesOpen, setVaultFilesOpen] = useState(false)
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
  const [activeStep, setActiveStep] = useState(null)
  const [chatError, setChatError] = useState('')
  const [messages, setMessages] = useState([])
  const [evidenceDrawerOpen, setEvidenceDrawerOpen] = useState(false)
  const [selectedEvidence, setSelectedEvidence] = useState({ messageId: null, ref: null })
  const [availableModels, setAvailableModels] = useState([])
  const [selectedModel, setSelectedModel] = useState(loadStoredModelId)
  const transcriptEndRef = useRef(null)
  const streamAbortRef = useRef(null)

  useEffect(() => {
    const controller = new AbortController()
    getModels({ signal: controller.signal })
      .then((data) => {
        const models = data.models || []
        setAvailableModels(models)
        setSelectedModel((current) => {
          const validCurrent = models.find((item) => item.id === current && item.configured)
          if (validCurrent) {
            return validCurrent.id
          }
          const defaultConfigured = models.find(
            (item) => item.id === data.default_model && item.configured,
          )
          const firstConfigured = models.find((item) => item.configured)
          const chosen = defaultConfigured?.id || firstConfigured?.id || data.default_model || ''
          if (chosen) {
            saveStoredModelId(chosen)
          }
          return chosen
        })
      })
      .catch((error) => {
        if (error.name !== 'AbortError') {
          setAvailableModels([])
        }
      })
    return () => controller.abort()
  }, [])

  useEffect(() => {
    const root = document.documentElement
    if (theme === 'light') {
      root.setAttribute('data-theme', 'light')
    } else {
      root.removeAttribute('data-theme')
    }
    try {
      window.localStorage.setItem(THEME_STORAGE_KEY, theme)
    } catch {
      // Ignore storage errors cleanly.
    }
  }, [theme])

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
      const loadedMessages = detail.messages || []
      setActiveConversationId(detail.id)
      setMessages(loadedMessages)
      saveActiveThreadId(vaultId, detail.id)
      selectLatestCitedMessage(loadedMessages)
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

  function selectLatestCitedMessage(msgList) {
    const latestWithCitations = [...(msgList || [])]
      .reverse()
      .find((msg) => msg.role === 'assistant' && msg.citations?.length > 0)
    if (latestWithCitations) {
      setSelectedEvidence({
        messageId: latestWithCitations.id,
        ref: latestWithCitations.citations[0].reference,
      })
    } else {
      setSelectedEvidence({ messageId: null, ref: null })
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
      transcriptEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' })
    }
  }, [messages.length, chatStatus])

  const selectedVault = vault.selection
  const isIndexed =
    (ingestion.status === 'success' && ingestion.vaultId === selectedVault?.vault_id)
    || Boolean(selectedVault?.is_indexed)
  const isStreaming = chatStatus === 'streaming'
  const busy = selectingVault || ingestion.status === 'loading' || isStreaming || threadLoading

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
      setEvidenceDrawerOpen(false)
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
    setSelectedEvidence({ messageId: null, ref: null })
    setEvidenceDrawerOpen(false)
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
      const loadedMessages = detail.messages || []
      setActiveConversationId(detail.id)
      setMessages(loadedMessages)
      saveActiveThreadId(selectedVault.vault_id, detail.id)
      selectLatestCitedMessage(loadedMessages)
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
          const nextMessages = nextDetail.messages || []
          setActiveConversationId(nextDetail.id)
          setMessages(nextMessages)
          saveActiveThreadId(selectedVault.vault_id, nextDetail.id)
          selectLatestCitedMessage(nextMessages)
        } else {
          clearActiveThreadId(selectedVault.vault_id)
          setActiveConversationId(null)
          setMessages([])
          setSelectedEvidence({ messageId: null, ref: null })
          setEvidenceDrawerOpen(false)
        }
      }
    } catch (error) {
      setChatStatus('error')
      setChatError(error.message)
    }
  }

  function handleInspectCitation(messageId, refNumber) {
    setSelectedEvidence({ messageId, ref: refNumber })
    setEvidenceDrawerOpen(true)
  }

  function handleStopStream() {
    streamAbortRef.current?.abort()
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

    const controller = new AbortController()
    streamAbortRef.current = controller

    const userMsgId = `local-user-${Date.now()}`
    const assistantMsgId = `local-assistant-${Date.now()}`
    const history = activeConversationId
      ? []
      : messages.slice(-12).map(({ role, content }) => ({ role, content }))

    setChatStatus('streaming')
    setActiveStep('contextualize')
    setChatError('')
    setQuestion('')
    setMessages((current) => [
      ...current,
      { id: userMsgId, role: 'user', content: submittedQuestion },
      {
        id: assistantMsgId,
        role: 'assistant',
        content: '',
        citations: [],
        metadata: null,
        streaming: true,
      },
    ])

    let streamedThreadId = activeConversationId

    const updateAssistantMessage = (updater) => {
      setMessages((current) =>
        current.map((msg) => (msg.id === assistantMsgId ? updater(msg) : msg)),
      )
    }

    try {
      await streamChatWithRecall(
        selectedVault.vault_id,
        submittedQuestion,
        history,
        activeConversationId,
        {
          signal: controller.signal,
          model: selectedModel || null,
          onEvent: (event) => {
            if (event.type === 'RUN_STARTED') {
              streamedThreadId = event.threadId || streamedThreadId
            } else if (event.type === 'STEP_STARTED') {
              setActiveStep(event.stepName)
            } else if (event.type === 'STATE_SNAPSHOT') {
              const snap = event.snapshot || {}
              const citations = snap.citations || []
              const metadata = {
                route: snap.route || null,
                retrieval_query: snap.retrievalQuery || null,
                evidence: snap.evidence || [],
              }
              updateAssistantMessage((msg) => ({
                ...msg,
                citations,
                metadata,
              }))
              if (citations.length > 0) {
                setSelectedEvidence({
                  messageId: assistantMsgId,
                  ref: citations[0].reference,
                })
              } else {
                setSelectedEvidence((current) =>
                  current.messageId === assistantMsgId
                    ? { messageId: null, ref: null }
                    : current,
                )
              }
            } else if (event.type === 'TEXT_MESSAGE_CONTENT') {
              const delta = event.delta || ''
              if (delta) {
                updateAssistantMessage((msg) => ({
                  ...msg,
                  content: `${msg.content}${delta}`,
                }))
              }
            } else if (event.type === 'RUN_FINISHED') {
              updateAssistantMessage((msg) => ({
                ...msg,
                streaming: false,
              }))
            }
          },
        },
      )

      updateAssistantMessage((msg) => ({ ...msg, streaming: false }))
      if (streamedThreadId) {
        setActiveConversationId(streamedThreadId)
        saveActiveThreadId(selectedVault.vault_id, streamedThreadId)
      }
      setChatStatus('idle')
      setActiveStep(null)

      listConversations(selectedVault.vault_id)
        .then((updatedList) => setConversations(updatedList))
        .catch(() => {})
    } catch (error) {
      setActiveStep(null)
      if (error.name === 'AbortError') {
        setMessages((current) =>
          current
            .filter((msg) => !(msg.id === assistantMsgId && !msg.content.trim()))
            .map((msg) =>
              msg.id === assistantMsgId ? { ...msg, streaming: false } : msg,
            ),
        )
        setChatStatus('idle')
        return
      }
      setMessages((current) => current.filter((msg) => msg.id !== assistantMsgId))
      setQuestion(submittedQuestion)
      setChatStatus('error')
      setChatError(error.message)
    } finally {
      if (streamAbortRef.current === controller) {
        streamAbortRef.current = null
      }
    }
  }

  function handleChatSubmit(event) {
    event.preventDefault()
    if (isStreaming) {
      handleStopStream()
      return
    }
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
  const evidenceMessage =
    messages.find((msg) => msg.id === selectedEvidence.messageId)
    || [...messages].reverse().find((msg) => msg.role === 'assistant' && msg.citations?.length > 0)
    || null
  const evidenceCount = evidenceMessage ? getEvidenceForMessage(evidenceMessage).length : 0

  return (
    <div className="app-layout">
      {sidebarOpen && (
        <aside className="sidebar" aria-label="Workspace navigation">
          <div className="sidebar-top">
            <a className="brand" href="/" aria-label="Recall home">
              <span className="brand-mark" aria-hidden="true">R</span>
              <span>recall</span>
            </a>
            <button
              type="button"
              className="icon-btn"
              onClick={() => setSidebarOpen(false)}
              aria-label="Collapse sidebar"
              title="Collapse sidebar"
            >
              ◧
            </button>
          </div>

          <button
            type="button"
            className="new-chat-btn"
            onClick={handleNewChat}
            disabled={!selectedVault || busy || (!activeConversationId && messages.length === 0)}
          >
            <span>+</span>
            <span>New chat</span>
          </button>

          <div className="sidebar-section">
            <div className="sidebar-section-header">
              <span className="eyebrow">CONVERSATIONS</span>
              {selectedVault && <span className="count-pill">{conversations.length}</span>}
            </div>

            <div className="thread-scroll">
              {!selectedVault && (
                <p className="sidebar-note">Connect a vault to load saved chats.</p>
              )}
              {selectedVault && conversationsLoading && conversations.length === 0 && (
                <p className="sidebar-note">Loading conversations…</p>
              )}
              {selectedVault && !conversationsLoading && conversations.length === 0 && (
                <p className="sidebar-note">No saved chats yet.</p>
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
                            <button className="thread-action-btn" type="submit" title="Save">
                              ✓
                            </button>
                            <button
                              className="thread-action-btn"
                              type="button"
                              onClick={handleCancelRename}
                              title="Cancel"
                            >
                              ✕
                            </button>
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
                                title="Rename"
                              >
                                ✎
                              </button>
                              <button
                                type="button"
                                className="thread-action-btn thread-delete-btn"
                                onClick={() => handleDeleteConversation(conversation.id)}
                                disabled={busy}
                                aria-label={`Delete ${conversation.title}`}
                                title="Delete"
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
            </div>
          </div>

          <div className="sidebar-vault">
            <div className="sidebar-section-header">
              <span className="eyebrow">VAULT</span>
              {selectedVault && (
                <button
                  type="button"
                  className="text-link-btn"
                  onClick={() => setVaultFilesOpen((open) => !open)}
                >
                  {vaultFilesOpen ? 'Hide files' : 'Files'}
                </button>
              )}
            </div>

            {selectedVault ? (
              <div className="vault-card">
                <div className="vault-card-row">
                  <div className="vault-name-group">
                    <span
                      className={`status-dot ${isIndexed ? 'status-dot-ok' : 'status-dot-warn'}`}
                      aria-hidden="true"
                    />
                    <span className="vault-name" title={selectedVault.name}>
                      {selectedVault.name}
                    </span>
                  </div>
                  <button
                    type="button"
                    className="mini-btn"
                    onClick={handleSelectVault}
                    disabled={busy || health.status !== 'connected'}
                  >
                    {selectingVault ? '…' : 'Change'}
                  </button>
                </div>
                <div className="vault-card-actions">
                  <span className="vault-status-text">
                    {isIndexed ? 'Indexed & ready' : 'Needs indexing'}
                  </span>
                  <button
                    type="button"
                    className="mini-btn mini-btn-accent"
                    onClick={handleIngest}
                    disabled={busy}
                  >
                    {ingestion.status === 'loading' ? 'Syncing…' : 'Sync'}
                  </button>
                </div>
              </div>
            ) : (
              <button
                type="button"
                className="select-vault-btn"
                onClick={handleSelectVault}
                disabled={busy || health.status !== 'connected'}
              >
                {selectingVault ? 'Choosing folder…' : 'Select Vault Folder'}
              </button>
            )}

            {selectionError && (
              <p className="sidebar-feedback sidebar-feedback-error" role="alert">
                {selectionError}
              </p>
            )}
            {vault.status === 'error' && (
              <p className="sidebar-feedback sidebar-feedback-error" role="alert">
                {vault.error}
              </p>
            )}
            {ingestion.status === 'error' && (
              <p className="sidebar-feedback sidebar-feedback-error" role="alert">
                {ingestion.error}
              </p>
            )}
            {ingestion.status === 'success' && ingestion.result && (
              <p
                className={`sidebar-feedback ${
                  ingestion.result.status === 'partial'
                    ? 'sidebar-feedback-warn'
                    : 'sidebar-feedback-ok'
                }`}
                role="status"
              >
                {ingestion.result.files_found} notes · {ingestion.result.chunks_indexed} chunks synced
              </p>
            )}

            {vaultFilesOpen && selectedVault && (
              <div className="vault-tree-container" aria-label="Selected vault file tree">
                {tree.length > 0 ? (
                  <VaultTreeNodes nodes={tree} />
                ) : (
                  <p className="sidebar-note">No Markdown files found.</p>
                )}
              </div>
            )}
          </div>
        </aside>
      )}

      <div className="main-column">
        <header className="topbar">
          <div className="topbar-left">
            {!sidebarOpen && (
              <button
                type="button"
                className="icon-btn"
                onClick={() => setSidebarOpen(true)}
                aria-label="Open sidebar"
                title="Open sidebar"
              >
                ◧
              </button>
            )}
            <div className="topbar-status">
              <span
                className={`status-dot ${
                  health.status === 'connected'
                    ? isIndexed
                      ? 'status-dot-ok'
                      : 'status-dot-warn'
                    : health.status === 'unavailable'
                      ? 'status-dot-err'
                      : 'status-dot-warn'
                }`}
                aria-hidden="true"
              />
              <span className="topbar-title">
                {activeConversation
                  ? activeConversation.title
                  : selectedVault
                    ? `${selectedVault.name} · ${isIndexed ? 'Indexed' : 'Not indexed'}`
                    : 'Recall'}
              </span>
            </div>
            {health.status === 'unavailable' && (
              <button
                type="button"
                className="mini-btn"
                onClick={() => setHealthCheckId((c) => c + 1)}
              >
                Retry API
              </button>
            )}
          </div>

          <div className="topbar-right">
            {selectedVault && isIndexed && (
              <button
                type="button"
                className="mini-btn"
                onClick={handleIngest}
                disabled={busy}
                title="Re-index changed Markdown files"
              >
                {ingestion.status === 'loading' ? 'Syncing…' : 'Sync'}
              </button>
            )}
            <button
              type="button"
              className={`mini-btn ${evidenceDrawerOpen ? 'mini-btn-active' : ''}`}
              onClick={() => setEvidenceDrawerOpen((open) => !open)}
              disabled={evidenceCount === 0 && !evidenceDrawerOpen}
            >
              Evidence ({evidenceCount})
            </button>
            <button
              type="button"
              className="icon-btn"
              onClick={() => setTheme((current) => (current === 'dark' ? 'light' : 'dark'))}
              aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
              title={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
            >
              {theme === 'dark' ? '☀' : '☾'}
            </button>
          </div>
        </header>

        <div className="workspace-body">
          <main className="chat-pane">
            <div className="chat-scroll">
              <div className="chat-column">
                {health.status === 'unavailable' && (
                  <div className="alert-banner" role="alert">
                    <strong>Recall API is unavailable.</strong>{' '}
                    {health.error || 'Start the FastAPI backend on port 8000.'}
                  </div>
                )}

                {threadLoading ? (
                  <div className="empty-state">
                    <p className="empty-copy">Loading conversation…</p>
                  </div>
                ) : messages.length === 0 ? (
                  <div className="empty-state">
                    <p className="eyebrow">LOCAL OBSIDIAN RAG · HYBRID + RERANKING</p>
                    <h1>Bring your notes back to mind.</h1>
                    <p className="empty-copy">
                      {!selectedVault
                        ? 'Select a local Markdown vault folder to start searching and chatting with grounded citations.'
                        : !isIndexed
                          ? `“${selectedVault.name}” is connected. Index its notes once to unlock grounded chat.`
                          : `Ask anything across “${selectedVault.name}” — exact keywords, concepts, or specific files and headings.`}
                    </p>
                    {(!selectedVault || !isIndexed) && (
                      <div className="empty-actions">
                        {!selectedVault ? (
                          <button
                            type="button"
                            className="primary-cta"
                            onClick={handleSelectVault}
                            disabled={busy || health.status !== 'connected'}
                          >
                            {selectingVault ? 'Choosing folder…' : 'Select Vault Folder'}
                          </button>
                        ) : (
                          <button
                            type="button"
                            className="primary-cta"
                            onClick={handleIngest}
                            disabled={busy}
                          >
                            {ingestion.status === 'loading' ? 'Indexing vault…' : 'Index Vault Notes'}
                          </button>
                        )}
                      </div>
                    )}
                  </div>
                ) : (
                  <div className="messages-stack" aria-live="polite">
                    {messages.map((message, index) => {
                      const prevMsg = index > 0 ? messages[index - 1] : null
                      return (
                        <ChatTurn
                          key={message.id || `${message.role}-${index}`}
                          message={message}
                          previousUserQuery={prevMsg?.role === 'user' ? prevMsg.content : null}
                          activeStep={message.streaming ? activeStep : null}
                          isEvidenceSelected={
                            evidenceDrawerOpen && selectedEvidence.messageId === message.id
                          }
                          focusedRef={
                            selectedEvidence.messageId === message.id
                              ? selectedEvidence.ref
                              : null
                          }
                          onInspectCitation={handleInspectCitation}
                        />
                      )
                    })}
                  </div>
                )}
                <div ref={transcriptEndRef} />
              </div>
            </div>

            <div className="composer-region">
              <div className="chat-column">
                {chatStatus === 'error' && chatError && (
                  <p className="composer-error" role="alert">
                    {chatError}
                  </p>
                )}
                <form className="composer-box" onSubmit={handleChatSubmit}>
                  <label className="visually-hidden" htmlFor="question">
                    Your question
                  </label>
                  <textarea
                    id="question"
                    className="composer-input"
                    placeholder={
                      isIndexed
                        ? 'Ask your notes… (Enter to send, Shift+Enter for new line)'
                        : 'Select and index a vault first'
                    }
                    rows="2"
                    value={question}
                    onChange={(event) => setQuestion(event.target.value)}
                    onKeyDown={handleQuestionKeyDown}
                    disabled={!isIndexed || (busy && !isStreaming)}
                  />
                  <div className="composer-actions">
                    <div className="composer-meta-left">
                      {availableModels.length > 0 && (
                        <label className="model-picker">
                          <span className="visually-hidden">Answer model</span>
                          <select
                            className="model-select"
                            value={selectedModel || ''}
                            onChange={(event) => {
                              const nextModel = event.target.value
                              setSelectedModel(nextModel)
                              saveStoredModelId(nextModel)
                            }}
                            disabled={isStreaming}
                            title="Select answer generation model"
                          >
                            {availableModels.map((item) => (
                              <option
                                key={item.id}
                                value={item.id}
                                disabled={!item.configured}
                              >
                                {item.label}{item.configured ? '' : ' (add key)'}
                              </option>
                            ))}
                          </select>
                        </label>
                      )}
                      <span className="composer-hint">
                        Hybrid BM25 + Dense · Local embeddings
                      </span>
                    </div>
                    <button
                      type="submit"
                      className={`send-circle-btn ${isStreaming ? 'send-circle-stop' : ''}`}
                      disabled={!isStreaming && (!isIndexed || busy)}
                      aria-label={isStreaming ? 'Stop generating' : 'Send question'}
                      title={isStreaming ? 'Stop generating' : 'Send (Enter)'}
                    >
                      {isStreaming ? '■' : '↑'}
                    </button>
                  </div>
                </form>
              </div>
            </div>
          </main>

          <EvidenceDrawer
            open={evidenceDrawerOpen}
            message={evidenceMessage}
            focusedRef={selectedEvidence.ref}
            onSelectRef={(refNum) =>
              setSelectedEvidence((current) => ({ ...current, ref: refNum }))
            }
            onClose={() => setEvidenceDrawerOpen(false)}
          />
        </div>
      </div>
    </div>
  )
}

export default App
