package com.xm.search.config;

import org.springframework.beans.factory.annotation.Qualifier;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.http.client.SimpleClientHttpRequestFactory;
import org.springframework.web.client.RestTemplate;

@Configuration
public class AppConfig {

    @Value("${embedding-service.connect-timeout-ms:5000}")
    private int embeddingConnectTimeoutMs;

    @Value("${embedding-service.read-timeout-ms:30000}")
    private int embeddingReadTimeoutMs;

    @Value("${ollama.connect-timeout-ms:5000}")
    private int ollamaConnectTimeoutMs;

    @Value("${ollama.read-timeout-ms:600000}")
    private int ollamaReadTimeoutMs;

    /**
     * RestTemplate for the local Python embedding-service (SentenceTransformer).
     */
    @Bean
    @Qualifier("embeddingRestTemplate")
    public RestTemplate embeddingRestTemplate() {
        SimpleClientHttpRequestFactory factory = new SimpleClientHttpRequestFactory();
        factory.setConnectTimeout(embeddingConnectTimeoutMs);
        factory.setReadTimeout(embeddingReadTimeoutMs);
        return new RestTemplate(factory);
    }

    /**
     * RestTemplate for Ollama local inference (Llama 3 70B).
     * Read timeout is 10 minutes to accommodate slow CPU generation.
     */
    @Bean
    @Qualifier("ollamaRestTemplate")
    public RestTemplate ollamaRestTemplate() {
        SimpleClientHttpRequestFactory factory = new SimpleClientHttpRequestFactory();
        factory.setConnectTimeout(ollamaConnectTimeoutMs);
        factory.setReadTimeout(ollamaReadTimeoutMs);
        return new RestTemplate(factory);
    }

    /**
     * RestTemplate for Qdrant REST API calls (port 6333).
     */
    @Bean
    @Qualifier("qdrantRestTemplate")
    public RestTemplate qdrantRestTemplate() {
        SimpleClientHttpRequestFactory factory = new SimpleClientHttpRequestFactory();
        factory.setConnectTimeout(5000);
        factory.setReadTimeout(10000);
        return new RestTemplate(factory);
    }
}
