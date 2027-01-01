// The language model that finds the way and looks for glass: any server that speaks the OpenAI chat format and takes pictures. Nothing is set for you:
//   AUTONOMY_MODEL_URL   up to and including /v1       AUTONOMY_MODEL   its name there       AUTONOMY_MODEL_KEY   only if the server wants one
// Every question sends a picture of the room to that server. Use one you are happy to show your home to.
export async function complete(messages, { maxTokens = 400, temperature = 0, signal, env = process.env, get = fetch } = {}) {
  const { AUTONOMY_MODEL_URL: url, AUTONOMY_MODEL: model, AUTONOMY_MODEL_KEY: key } = env; if (!url || !model) throw new Error('no model: set AUTONOMY_MODEL_URL and AUTONOMY_MODEL');
  const r = await get(`${url.replace(/\/+$/, '')}/chat/completions`, { method: 'POST', signal, headers: { 'content-type': 'application/json', ...(key ? { authorization: `Bearer ${key}` } : {}) }, body: JSON.stringify({ model, messages, temperature, max_tokens: maxTokens }) });
  if (!r.ok) throw new Error(`the model answered HTTP ${r.status}`);
  const text = (await r.json()).choices?.[0]?.message?.content; if (typeof text !== 'string' || !text.trim()) throw new Error('the model answered nothing'); return { text, model };
}
