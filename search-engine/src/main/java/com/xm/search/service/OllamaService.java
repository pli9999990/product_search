package com.xm.search.service;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Qualifier;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.HttpEntity;
import org.springframework.http.HttpHeaders;
import org.springframework.http.MediaType;
import org.springframework.stereotype.Service;
import org.springframework.web.client.RestTemplate;

import java.util.HashMap;
import java.util.Map;

/**
 * Calls the local Ollama server to generate a natural-language answer.
 *
 * Ollama /api/generate contract:
 *   POST http://localhost:11434/api/generate
 *   Body    : { "model": "llama3:70b", "prompt": "...", "stream": false }
 *   Response: { "response": "...", ... }
 */
@Service
public class OllamaService {

    private static final Logger log = LoggerFactory.getLogger(OllamaService.class);

    private final RestTemplate restTemplate;

    @Value("${ollama.base-url}")
    private String ollamaBaseUrl;

    @Value("${ollama.model}")
    private String ollamaModel;

    public OllamaService(@Qualifier("ollamaRestTemplate") RestTemplate ollamaRestTemplate) {
        this.restTemplate = ollamaRestTemplate;
    }

    /**
     * Send a prompt to Ollama and return the generated text response.
     *
     * @param prompt full prompt string (query + product context)
     * @return generated answer text
     */
    public String generate(String prompt) {
        log.debug("Sending prompt to Ollama model '{}'", ollamaModel);

        HttpHeaders headers = new HttpHeaders();
        headers.setContentType(MediaType.APPLICATION_JSON);

        Map<String, Object> body = new HashMap<String, Object>();
        body.put("model",  ollamaModel);
        body.put("prompt", prompt);
        body.put("stream", false);

        HttpEntity<Map<String, Object>> entity =
            new HttpEntity<Map<String, Object>>(body, headers);

        @SuppressWarnings("unchecked")
        Map<String, Object> response = restTemplate.postForObject(
            ollamaBaseUrl.replaceAll("/$", "") + "/api/generate",
            entity,
            Map.class
        );

        if (response == null || !response.containsKey("response")) {
            throw new IllegalStateException(
                "No 'response' field from Ollama. Ensure 'ollama serve' is running " +
                "and the model is pulled with 'ollama pull " + ollamaModel + "'."
            );
        }

        return response.get("response").toString().trim();
    }
}
