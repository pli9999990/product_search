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
import java.util.List;
import java.util.Map;

/**
 * Generates dense embeddings by calling the local Python embedding-service.
 *
 * Embedding-service contract:
 *   POST http://localhost:5000/embed
 *   Body    : { "text": "<query>" }
 *   Response: { "embedding": [float, ...] }
 *
 * The service wraps SentenceTransformer('all-MiniLM-L6-v2'), which produces
 * 384-dimensional L2-normalised vectors – matching the Qdrant collection.
 */
@Service
public class EmbeddingService {

    private static final Logger log = LoggerFactory.getLogger(EmbeddingService.class);

    private final RestTemplate restTemplate;

    @Value("${embedding-service.base-url}")
    private String embeddingServiceUrl;

    public EmbeddingService(@Qualifier("embeddingRestTemplate") RestTemplate embeddingRestTemplate) {
        this.restTemplate = embeddingRestTemplate;
    }

    /**
     * Embed a single query string via the local embedding-service.
     *
     * @param query raw search query
     * @return float array representing the 384-dim embedding vector
     */
    public float[] embed(String query) {
        log.debug("Embedding query: '{}'", query);

        HttpHeaders headers = new HttpHeaders();
        headers.setContentType(MediaType.APPLICATION_JSON);

        Map<String, Object> body = new HashMap<String, Object>();
        body.put("text", query);

        HttpEntity<Map<String, Object>> entity =
            new HttpEntity<Map<String, Object>>(body, headers);

        @SuppressWarnings("unchecked")
        Map<String, Object> response = restTemplate.postForObject(
            embeddingServiceUrl.replaceAll("/$", "") + "/embed",
            entity,
            Map.class
        );

        if (response == null || !response.containsKey("embedding")) {
            throw new IllegalStateException(
                "No 'embedding' field in embedding-service response. "
                + "Ensure the embedding-service container is running."
            );
        }

        @SuppressWarnings("unchecked")
        List<Number> vec = (List<Number>) response.get("embedding");
        float[] floats = new float[vec.size()];
        for (int i = 0; i < vec.size(); i++) {
            floats[i] = vec.get(i).floatValue();
        }
        log.debug("Embedding dimension: {}", floats.length);
        return floats;
    }
}
