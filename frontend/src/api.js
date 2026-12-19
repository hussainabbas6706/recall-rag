export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || '/api'

async function readJsonResponse(response) {
  try {
    return await response.json()
  } catch {
    throw new Error(`The API returned an unreadable response (HTTP ${response.status}).`)
  }
}

function formatErrorDetail(data, status) {
  const detail = data?.detail
  const message = Array.isArray(detail)
    ? detail.map((item) => item.msg).filter(Boolean).join('; ')
    : detail
  return message || `Request failed with HTTP ${status}.`
}

async function requestJson(path, options = {}) {
  const response = await fetch(`${API_BASE_URL}${path}`, options)
  if (response.status === 204) {
    return null
  }
  const data = await readJsonResponse(response)
  if (!response.ok) {
    throw new Error(formatErrorDetail(data, response.status))
  }
  return data
}

function postJson(path, payload, { method = 'POST', signal } = {}) {
  return requestJson(path, {
    method,
    signal,
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
}

export async function getHealth({ signal } = {}) {
  const health = await requestJson('/health', { signal })
  if (!health || health.status !== 'ok' || typeof health.service !== 'string') {
    throw new Error('The API returned an unexpected health response.')
  }
  return health
}

export async function getVault({ signal } = {}) {
  const data = await requestJson('/vault', { signal })
  if (!Array.isArray(data?.entries)) {
    throw new Error('The API returned an unexpected vault listing.')
  }
  return data.entries
}

export async function getVaultSelection({ signal } = {}) {
  const data = await requestJson('/vault/selection', { signal })
  if (data === null) {
    return null
  }
  if (
    typeof data.vault_id !== 'string'
    || typeof data.name !== 'string'
    || !Array.isArray(data.entries)
  ) {
    throw new Error('The API returned an unexpected vault selection.')
  }
  return data
}

export function selectVaultFolder() {
  return requestJson('/vault/select', { method: 'POST' })
}

export function ingestVault(vaultId) {
  return postJson('/ingest', { vault_id: vaultId })
}

export async function listConversations(vaultId, { signal } = {}) {
  const params = new URLSearchParams({ vault_id: vaultId })
  const data = await requestJson(`/conversations?${params.toString()}`, { signal })
  if (!Array.isArray(data?.conversations)) {
    throw new Error('The API returned an unexpected conversation list.')
  }
  return data.conversations
}

export function createConversation(vaultId, title = null) {
  return postJson('/conversations', {
    vault_id: vaultId,
    ...(title ? { title } : {}),
  })
}

export function getConversation(vaultId, conversationId, { signal } = {}) {
  const params = new URLSearchParams({ vault_id: vaultId })
  return requestJson(
    `/conversations/${encodeURIComponent(conversationId)}?${params.toString()}`,
    { signal },
  )
}

export function renameConversation(vaultId, conversationId, title) {
  return postJson(
    `/conversations/${encodeURIComponent(conversationId)}`,
    { vault_id: vaultId, title },
    { method: 'PATCH' },
  )
}

export function deleteConversation(vaultId, conversationId) {
  const params = new URLSearchParams({ vault_id: vaultId })
  return requestJson(
    `/conversations/${encodeURIComponent(conversationId)}?${params.toString()}`,
    { method: 'DELETE' },
  )
}

export function chatWithRecall(vaultId, query, history, conversationId = null) {
  return postJson('/chat', {
    vault_id: vaultId,
    query,
    history,
    ...(conversationId ? { conversation_id: conversationId } : {}),
  })
}
